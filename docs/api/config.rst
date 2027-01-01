Configuration
=============

For workflow context see :doc:`../guides/quickstart`, :doc:`../guides/configuration`,
and :doc:`../guides/surface_engineering`.

.. py:module:: metalsurfer

.. py:class:: AdsorptionConfig

   Configuration for adsorption screening, Bayesian search, and saturation.

   Primary knobs: ``model_name``, ``num_conformers``, and ``num_placements``.
   For dissociative adsorption (e.g. H₂ → 2H), set
   ``enable_dissociative_placement=True`` and usually ``skip_topology_check=True``
   so connectivity filters allow fragmented adsorbates. Use ``run_*_bo`` (or
   YAML ``campaign: adsorption_bo`` / ``saturation_bo``) for Bayesian placement
   selection; nested ``bo`` (:class:`~metalsurfer.BOConfig`) hyperparameters
   only. Flat ``bo_*`` constructor / YAML keys are rejected—use nested
   ``bo:`` / ``bo.transfer:``.
   Reference energies remain isolated-molecule
   energies; positive :math:`E_\mathrm{ads}` can result when the relaxed adsorbate
   dissociates.

   Source: :mod:`metalsurfer.config`

Field reference
---------------

Every attribute on :class:`~metalsurfer.AdsorptionConfig` is documented once below,
grouped by pipeline stage. Defaults match the installed package version; when in
doubt, inspect ``metalsurfer.config.AdsorptionConfig`` in source.

Substrate-related settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

``material_type`` is not an ``AdsorptionConfig`` field; set it on the
substrate (:doc:`surface_prep`). See :doc:`../guides/configuration`.

``top_layer_tolerance``
   **Type:** ``float`` · **Default:** ``0.5`` (Å)

   Thickness along the surface normal used to (1) identify top-layer atoms for
   the optional ``topology`` slab plugin and (2), when ``relax_top_layer=True``
   on prep, cluster slab heights and peel sparse decorations and chemically
   disjoint adsorbate overlayers to anchor the top substrate layer, leaving all
   atoms within ``top_layer_tolerance`` of (or above) that layer free during
   adsorption (distinct from the stepped site-discovery mask). Larger values
   (e.g. ``≈2.1`` Å) free multiple Cu(111) layers on thin multi-layer slabs.

``symmetry_tolerance``
   **Type:** ``float`` · **Default:** ``0.1`` (Å)

   Distance tolerance for the optional spglib pass that keeps one
   representative of each crystallographically equivalent site after geometric
   clustering. Applied to the clustered list for molecular sampling only
   (different classified ``site_type`` values stay separate; ``site_source`` is
   ignored). Dissociative pairs and adatom hollows use the clustered set without
   this pass. When substrate symmetry is broken, sampling falls back to the
   clustered list.

``min_pbc_image_separation``
   **Type:** ``float`` · **Default:** ``8.0`` (Å)

   Minimum periodic-image separation (in-plane for 2D slabs, 3D for porous
   frameworks). Used by
   :func:`~metalsurfer.surface_prep.resize_substrate_for_molecule` during prep,
   and by :func:`~metalsurfer.surface_prep.validate_substrate` during campaign
   molecule preamble checks (nanoparticle vacuum margins and supercell sizing
   once conformer diameters are known).

``vacuum_box_size``
   **Type:** ``float`` · **Default:** ``20.0`` (Å)

   Edge length of the cubic simulation cell for isolated conformer generation and
   gas-phase reference energy calculations.

``slab_relaxation_mode``
   **Type:** ``Literal["none", "ionic_only", "cell_only", "full"]`` · **Default:** ``"ionic_only"``

   Controls prep-time relaxation during :func:`~metalsurfer.surface_prep.prepare_substrate`
   (TorchSim ``ts.optimize()`` by default for ``TorchSimCalculator``, with ASE
   fallback for non-TorchSim calculators or 2D cell-constrained slabs).
   ``"ionic_only"`` equilibrates substrate ionic positions before campaigns (default);
   ``"none"`` skips prep relaxation (literature slabs, hand-built clusters);
   ``"cell_only"`` / ``"full"`` allow cell degrees of freedom (masking out-of-plane
   vacuum/shear components on 2D slabs, and rejected on 0D nanoparticles) and
   require stress (default UMA ``oc25`` does not). See :doc:`../api/surface_prep`.

``slab_relaxation_optimizer``
   **Type:** ``Literal["lbfgs", "bfgs", "fire"]`` · **Default:** ``"lbfgs"``

   Optimizer for prep-time slab relaxation.

``slab_relaxation_fmax``
   **Type:** ``float | None`` · **Default:** ``None``

   Force convergence threshold for prep relaxation. When ``None``, falls back to
   ``fmax``. The ``fmax <= max_force_convergence`` validation applies only to
   placement ``fmax`` (not prep ``slab_relaxation_fmax`` or
   ``adatom_relaxation_fmax``); ``adatom_relaxation_fmax=None`` falls back to
   ``config.slab_relaxation_fmax`` (and then ``config.fmax``).

``slab_relaxation_steps``
   **Type:** ``int`` · **Default:** ``200``

   Maximum optimizer steps for prep-time slab relaxation.

Conformers
~~~~~~~~~~

``num_conformers``
   **Type:** ``int`` · **Default:** ``10``

   Number of distinct 3D conformers generated per SMILES before placement
   enumeration. More conformers increase coverage of flexible molecules at higher
   compute cost.

``conformer_weighting``
   **Type:** ``Literal["uniform", "boltzmann"]`` · **Default:** ``"boltzmann"``

   Conformer prior for placement-spec selection. ``"uniform"`` keeps the
   conformer-agnostic stratified draw; ``"boltzmann"`` allocates the
   enumerated spec slots per conformer in proportion to
   ``exp(-(E_i - E_min) / (k_B * boltzmann_temperature))`` using the MMFF /
   MLIP energies produced during conformer generation
   (``create_conformers_from_smiles``). When those energies
   are unavailable (e.g. no calculator, or a length mismatch), the draw
   degrades gracefully to uniform and a warning is logged. The allocation is
   fully deterministic (no RNG); only the within-conformer seeded tie-break
   remains, so the same config + energies + seed always yields the same specs.

``boltzmann_temperature``
   **Type:** ``float`` · **Default:** ``300.0`` (K)

   Weighting temperature for ``conformer_weighting="boltzmann"``. This is **not**
   a stochastic pre-filter: it only sets how sharply the deterministic
   per-conformer spec allocation is skewed toward low-energy conformers. Higher
   values flatten the prior toward uniform; lower values concentrate specs on
   the lowest-energy conformers. Ignored when weighting is uniform.

Site detection
~~~~~~~~~~~~~~

``site_generator``
   **Type:** ``Literal["auto", "rolling_probe", "voronoi", "topology"]`` · **Default:** ``"auto"``

   Plugin that enumerates raw adsorption-site candidates before exact
   support-cardinality classification. ``"auto"`` runs ``rolling_probe`` on
   slabs and nanoparticles, and composes ``rolling_probe`` (pore walls) with
   ``voronoi`` (free-volume voids, when ``site_include_voids=True``) on porous
   frameworks. Explicit ``"rolling_probe"`` works on all three material types;
   ``"voronoi"`` is porous-only (void centres); ``"topology"`` is slab /
   nanoparticle only (fast crystal / hull mesh). Incompatible pairs raise at
   validation.

``site_probe_radius``
   **Type:** ``float`` · **Default:** ``1.0`` (Å)

   Radius of the rolling probe sphere rolled outside each framework atom's
   covalent radius (expanded sphere ``R_i = r_i + site_probe_radius``). Smaller
   values resolve tighter crevices and sub-terrace pockets; larger values filter
   for more open adsorption sites. Used by ``rolling_probe`` (expanded sphere
   radius), ``topology`` (filters slab and nanoparticle candidates by probe
   clearance ``>= site_probe_radius``), and ``auto`` across all material types
   (including the cylindrical lower floor for porous auto-void clearance when
   ``site_void_min_clearance=None``).

``site_contact_tolerance``
   **Type:** ``float`` · **Default:** ``0.12`` (Å)

   Co-tangency shell tolerance (Å) for support-shell completion in
   ``rolling_probe``. Framework atoms whose expanded sphere lies within
   ``site_contact_tolerance`` of a clash-free probe contact join its support
   shell, automatically merging 4-fold (and higher-order) hollows on ``(100)``
   slabs and cuboctahedral facets without heuristic post-passes.

``site_include_voids``
   **Type:** ``bool`` · **Default:** ``True``

   On ``material_type="porous"`` with ``site_generator="auto"``, compose 3D
   periodic Voronoi free-volume pore centres (``voronoi``) alongside wall-near
   contacts (``rolling_probe``). Set ``False`` to sample porous **walls only**
   without free-volume pore centres. Ignored on slabs and nanoparticles.

``site_void_min_clearance``
   **Type:** ``float | None`` · **Default:** ``None`` (auto; ``1.5`` Å standalone)

   Minimum per-element radius-subtracted free-volume clearance
   (``min_i (||x - R_i|| - r_i)``) in Å required to emit a 3D Voronoi ``pore``
   void site on porous frameworks. When ``None`` (default) under
   ``site_generator="auto"``, placement adapts porous void clearance to the
   smallest sampled adsorbate's cross-section (bounded below by
   ``site_probe_radius``, default ``1.0`` Å, auto-widening tight ``~1.0–1.4`` Å
   pores for tiny adsorbates like ``H``/``H2`` when none exist at ``1.5`` Å,
   and filtering out narrow pockets for bulky molecules like ``PMe3``/``camphor``).
   An explicit positive float overrides auto-adaptation verbatim.

``side_policy``
   **Type:** ``Literal["all", "positive", "negative"]`` · **Default:** ``"positive"``

   Face filter on **2D (slab) PBC only** (keyed in the site cache).
   ``"positive"`` keeps the vacuum-richer face along ``a × b``; ``"negative"``
   keeps the opposite face; ``"all"`` keeps both faces. On nanoparticles and
   porous frameworks the knob is ignored (NP keeps exterior sites; porous keeps
   all walls).

``site_equivalence_tolerance``
   **Type:** ``float`` · **Default:** ``0.05`` (Å)

   Tolerance for merging geometrically near-duplicate sites after initial
   detection (shortest-periodic-distance aware; fingerprint-aware clustering on
   support-atom symbols, distance bins, and side label — not classified
   ``site_type``). Origin tags (``site_source``) do not participate.
   This is the uniqueness metric shared by molecular placement, dissociative
   hollow pairs, and adatom hollow selection. Spglib symmetry reduction is a
   separate later pass controlled by ``symmetry_tolerance`` (molecular sampling
   only).

Placement generation
~~~~~~~~~~~~~~~~~~~~

``num_placements``
   **Type:** ``int | None`` · **Default:** ``None``

   Target number of placement candidates evaluated per molecule (non-BO). For
   BO candidate pool sizing, see ``bo.candidate_pool_size``. When ``None``,
   autotunes at runtime from GPU memory probing via TorchSim autobatcher
   settings. Set explicitly for reproducible small demos or fixed budgets on CPU.

``placement_x_range``, ``placement_y_range``
   **Type:** ``tuple[float, float] | None`` · **Default:** ``None`` (Å)

   In-plane salvage box for clash descent and (when clash descent is off)
   discrete XY recovery. When ``None`` (default), clash descent auto-scales
   bounds to ``±max(0.5 Å, r_footprint)`` and discrete XY uses ``(-0.5, 0.5)``.
   Any explicit ``(lo, hi)`` tuple is respected verbatim as a hard cap
   (including ``(0.0, 0.0)`` to disable lateral travel completely).

``placement_distance_recovery``
   **Type:** ``bool`` · **Default:** ``True``

   After ``too_close`` / ``too_far`` / ``contact_distance_too_large`` /
   ``insufficient_contact_atoms`` / ``vdw_overlap``, apply one analytic height
   nudge within the placement *z* window when penetration is along the surface
   normal (mostly in-plane clashes skip height), then optionally run
   ``placement_clash_descent``. ``adsorbate_overlap`` skips height. When clash
   descent is off, discrete XY offsets within ``placement_x_range`` /
   ``placement_y_range`` are used. Set ``False`` for binary accept/reject.

``placement_clash_descent``
   **Type:** ``bool`` · **Default:** ``True``

   Bounded Packmol-style rigid-body overlap descent during distance recovery
   and n-tuplet near-miss / pre-relax packing. Bounds scale with molecule
   footprint and the height window. Substrate contacts use the covalent crash
   floor (``max(min_initial_distance, min_contact_ratio * (r_i + r_j))``);
   pre-adsorbed / packed adsorbate contacts use ``connectivity_multiplier``
   on the covalent radius sum so clash descent matches the shared
   adsorbate–adsorbate disconnect gate. When ``False``, recovery
   falls back to discrete XY jitter only and n-tuplet rejects overlapping
   packs (no hard-skip alternate path). Disabled entirely when
   ``placement_distance_recovery`` is ``False`` for the recovery path.

``flat_aromatic_parallel_fraction``
   **Type:** ``float | None`` · **Default:** ``None``

   Fraction of flat-aromatic placements oriented parallel (π-stacking) versus
   electronegative-atom-down. When ``None`` (default), defers to
   ``adaptive_parallel_fraction`` (molecule-aware estimate when ``True``,
   ``0.5`` when ``False``). Any explicit float in ``[0, 1]`` overrides
   adaptive mode directly.

``adaptive_parallel_fraction``
   **Type:** ``bool`` · **Default:** ``True``

   When ``True`` (default) and ``flat_aromatic_parallel_fraction`` is ``None``,
   uses a molecule-aware parallel fraction estimate (high for pure aromatics,
   low for strong EN-down binders). Ignored when
   ``flat_aromatic_parallel_fraction`` is explicitly set.

``placement_filter``
   **Type:** ``Callable[[PlacementSpec], bool] | None`` · **Default:** ``None``

   Optional callback to reject placement specifications before materialization.
   Receives a :class:`~metalsurfer.models.PlacementSpec`; return ``False`` to skip.

``placement_retry_enabled``
   **Type:** ``bool`` · **Default:** ``True``

   When the first one-shot fill pass is short of ``num_placements`` and at
   least one spec failed materialization, contact-family bans were recorded, or
   the initial pool was undersized, run one diversity round that
   re-enumerates excluding those exact failed-spec keys, same-height
   ``z_fraction`` siblings after ``too_close`` / ``vdw_overlap`` /
   ``adsorbate_overlap`` (with full ``(conformer_index, site_index)`` pairs
   banned after 3 repeated ``adsorbate_overlap`` failures), and
   orientation/tilt families after ``insufficient_contact_*`` /
   ``infeasible_pose`` failures (pose failures do not ban sibling sites that
   share an ``env_fingerprint``).

``placement_retry_oversample_max``
   **Type:** ``float`` · **Default:** ``2.0`` · **Valid range:** ``>= 1.0``

   Cap on specs requested for one-shot fill as a multiple of the placement
   target (``min(capacity, num_placements * oversample)`` when capacity
   clamping is on). Specs are materialized in chunks of about
   ``num_placements`` and stop early once the target is met.

``placement_fill_clamp_to_capacity``
   **Type:** ``bool`` · **Default:** ``True``

   Clamp the effective placement target to the enumerable spec capacity
   (``estimate_placement_spec_capacity``) so fill cannot request more successes
   than occupancy-pruned enumeration can supply.

``n_jobs``
   **Type:** ``int`` · **Default:** ``-2``

   Global CPU-parallelism knob (joblib-style ``n_jobs``): ``1`` is serial,
   positive values use that many workers, ``-1`` uses all CPUs, and ``-2``
   uses all but one CPU. Shared default
   (:data:`~metalsurfer._numeric_defaults.DEFAULT_N_JOBS`) for config,
   ``rolling_probe`` site discovery, placement materialization threads
   (unless ``placement_materialize_workers`` overrides it), and BO surrogate
   forest training plus per-tree uncertainty prediction. Direct library
   helpers use the same ``-2`` default when ``n_jobs`` is omitted. Must not
   be ``0``.

``placement_materialize_workers``
   **Type:** ``int | None`` · **Default:** ``None``

   Thread-pool size override for per-spec placement materialization
   (joblib-style ``n_jobs``). ``None`` inherits the global ``n_jobs``. When
   set: ``1`` is serial, positive values use that many workers, ``-1`` uses
   all CPUs, and ``-2`` uses all but one CPU. Must not be ``0``.
   Advanced callers that materialize specs directly use
   :func:`~metalsurfer.placement.generators.generate_placements_from_specs`
   (pool size via
   :func:`~metalsurfer.placement.generators.resolve_materialize_workers`).

Initial placement validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``min_initial_distance``
    **Type:** ``float`` · **Default:** ``1.5`` (Å)

    Absolute floor (Å) on mol–substrate pairs. The distance gate uses the
    larger of this value and ``covalent_sum * min_contact_ratio``. Typical
    C/N/O–metal pairs are limited by the ratio. This floor is what limits
    light atoms (H). It is not a stand-in radius, and it is not applied to
    adsorbate–adsorbate fusion.

``min_adsorbate_separation``
    **Type:** ``float`` · **Default:** ``1.5`` (Å)

    In-plane occupancy clearance (Å): catalog site anchors closer than this
    (MIC, normal-projected) to existing adsorbate atoms are dropped under
    coverage. Atoms more than 2 Å behind the site (``mic·n > 2`` for
    ``mic = site - existing``) are ignored, so a ligand on the far side of a
    nanoparticle does not occupy the opposite face. Adsorbate–adsorbate bonding
    is gated by
    ``connectivity_multiplier`` instead (``adsorbate_overlap``). Clash and
    disconnect paths require tabulated covalent radii and fail loud when a
    symbol has none.

``occupancy_use_footprint``
   **Type:** ``bool`` · **Default:** ``True``

   After the in-plane occupancy gate, rank survivors by lateral footprint
   clearance (incoming in-plane disk vs existing atom covalent radii). Does
   not prune sites; fill and clash recovery handle residual packing.

``occupancy_footprint_scale``
   **Type:** ``float`` · **Default:** ``0.85`` · **Valid range:** ``(0, 2]``

   Scale applied to the incoming COM-centred in-plane footprint radius
   (thickness / bond axis removed). Used for ranking and clash lateral bounds.

``min_contact_ratio``
   **Type:** ``float`` · **Default:** ``0.8`` · **Valid range:** ``[0.5, 1.2]``

   Covalent crash floor: a mol–substrate pair is too close when
   ``d <= ratio * (r_i + r_j)``, then raised to ``min_initial_distance``.
   The same floor is used by validation, the height solver, and substrate
   columns of clash descent. Typical C/N/O–metal pairs are limited here;
   light atoms (H) are limited by the absolute floor.

``max_initial_distance``
   **Type:** ``float | None`` · **Default:** ``None`` (Å)

   Optional upper bound on initial adsorbate–surface distance. When set, must
   be finite and positive, and rejects placements starting too far from the
   surface.

``strict_initial_placement``
   **Type:** ``bool`` · **Default:** ``False``

   Turn on the contact-quality gate. Order: (1) closest pair no farther than
   ``max_closest_approach``, (2) at least ``min_contact_atoms`` atoms with
   ``d <= contact_covalent_scale * (r_i + r_j)``, (3) with
   ``require_multiple_contact``, those contact distances must not spread too
   much. Independent of van der Waals rejection; use ``reject_vdw_overlaps``
   for that.

``reject_vdw_overlaps``
   **Type:** ``bool`` · **Default:** ``False``

   Also reject mol–substrate pairs with
   ``d <= vdw_overlap_scale * (R_i + R_j)`` on tabulated van der Waals
   radii. Adsorbate–adsorbate fusion stays on ``connectivity_multiplier``
   and covalent radii. Independent of ``strict_initial_placement`` — note
   that enabling both with the default ``max_closest_approach=3.0`` Å can
   leave no feasible window on metals whose summed vdW radii exceed 3.0 Å
   unless ``max_closest_approach`` is raised or ``vdw_overlap_scale`` lowered.

``vdw_overlap_scale``
   **Type:** ``float`` · **Default:** ``1.0``

   Scale on summed tabulated van der Waals radii when ``reject_vdw_overlaps``
   is on. A pair overlaps when ``d <= scale * (R_i + R_j)``. Values ``> 1``
   are stricter; ``< 1`` more lenient. Not multiplied by
   ``connectivity_multiplier``.

``max_closest_approach``
   **Type:** ``float`` · **Default:** ``3.0`` (Å)

   Cap on the closest adsorbate–surface distance when contact quality is on.
   Rejects starts that are still too far from the surface. Distinct from
   ``contact_covalent_scale`` (which only counts contacting atoms) and from
   ``min_contact_ratio`` (always-on covalent floor).

``min_contact_atoms``
   **Type:** ``int`` · **Default:** ``1``

   Minimum molecule atoms in covalent contact with the surface
   (``d <= contact_covalent_scale * (r_i + r_j)``) under contact-quality
   checks.

``contact_covalent_scale``
   **Type:** ``float`` · **Default:** ``1.35`` · **Valid range:** ``[0.5, 2.0]``

   Scale on summed covalent radii for counting an adsorbate atom as in
   contact. An atom counts when some slab pair has
   ``d <= scale * (r_i + r_j)``.

``require_multiple_contact``
   **Type:** ``bool`` · **Default:** ``False``

   Same contact-quality gate as ``strict_initial_placement``, but require at
   least ``max(2, min_contact_atoms)`` contacting atoms and reject a large
   spread among those contact distances. Useful for bidentate or flat
   adsorbates.

Relaxation and MLIP
~~~~~~~~~~~~~~~~~~~

``model_name``
   **Type:** ``str`` · **Default:** ``"uma-s-1p2"``

   FairChem/UMA model identifier passed to TorchSim for energy and force
   evaluations during relaxation and reference calculations.

``task_name``
   **Type:** ``str`` · **Default:** ``"oc25"``

   UMA/FairChem task head used for energy and force evaluation. ``"oc25"``
   targets (electro)catalysis and requires a 1.2+ checkpoint (``uma-s-1p2`` or
   ``uma-s-1p2p1``); use ``"oc20"`` with ``uma-s-1p1`` / ``uma-m-1p1``.
   ``uma-s-1p2p1-ft-d4rev`` accepts only ``"omol"``.
   ``uma-s-1p2p1-ft-r2scan`` accepts only ``"omat"``. The library default
   stays ``uma-s-1p2`` / ``"oc25"``.

``dispersion``
   **Type:** ``Literal["none", "d3"]`` · **Default:** ``"none"``

   Optional TorchSim DFT-D3(BJ) added to the UMA energy, forces, and stress
   via ``SumModel``, so batched relaxations and single-points stay consistent.
   ``"d3"`` is allowed only for a base UMA ``omat`` head (PBE parameters:
   ``uma-s-1p1``, ``uma-m-1p1``, ``uma-s-1p2``, ``uma-s-1p2p1``) and for
   ``uma-s-1p2p1-ft-r2scan`` (r²SCAN parameters). Heads whose labels already
   include dispersion (``oc25``, ``omol``, ``odac``, ``omc``, and
   ``uma-s-1p2p1-ft-d4rev``) reject it, as do ``oc20`` and ``oc22`` (no
   published preset). TorchSim uses a hard 95 Bohr cutoff, which is wider
   than fairchem's ASE D3 wrapper (15 Å with C5 smoothing). Reference D3
   tables are loaded automatically via FairChem's cache
   (``~/.cache/nvalchemiops/dftd3_parameters.pt``); on offline compute nodes,
   pre-stage that file or set ``METALSURFER_D3_PARAM_FILE``. Default is off.

``device``
    **Type:** ``str`` · **Default:** ``"cuda"``

    Compute device for MLIP calculations. Accepts ``"cpu"``, ``"cuda"``, or
    ``"cuda:<int>"`` (a specific GPU index; bare ``"cuda"`` is canonicalized to
    the active CUDA device index internally). On ``"cpu"``, the VRAM probe is
    skipped and autotuning falls back to capacity ``1``, so set
    ``num_placements`` / ``bo.initial_random`` / ``bo.batch_size`` explicitly.

``fmax``
   **Type:** ``float`` · **Default:** ``0.05`` (eV/Å)

   Maximum force magnitude for adsorbate–slab and reference-molecule optimization
   convergence. Must be ``<= max_force_convergence`` (otherwise ``ValueError``
   is raised at config construction), so raising ``fmax`` above the default
   ``0.05`` eV/Å requires raising ``max_force_convergence`` as well.

``relaxation_steps``
   **Type:** ``int`` · **Default:** ``200``

   Maximum TorchSim optimization steps for adsorbate–slab relaxations.

``reference_optimization_steps``
   **Type:** ``int`` · **Default:** ``100``

   Optimizer steps for isolated gas-phase reference molecule calculations used in
   :math:`E_\mathrm{ads} = E_\mathrm{adslab} - E_\mathrm{slab} - E_\mathrm{molecule}`.

``ts_optimizer``
   **Type:** ``Literal["fire", "lbfgs", "bfgs"]`` · **Default:** ``"fire"``

   TorchSim optimizer used during MLIP relaxation.

``steps_between_swaps``
   **Type:** ``int`` · **Default:** ``5``

   Optimizer step interval at which TorchSim's ``InFlightAutoBatcher`` checks
   convergence and swaps finished systems out of the active batch.

``autobatcher_max_memory_padding``
   **Type:** ``float`` · **Default:** ``0.5`` · **Valid range:** ``[0.1, 1.0]``

   Fraction of GPU memory reserved as headroom when probing parallel batch capacity
   for placement relaxation. Lower values allow larger batches; higher values reduce
   OOM risk.

``autobatcher_max_memory_scaler``
   **Type:** ``float | None`` · **Default:** ``None``

   Optional override for TorchSim memory scaler. When set, must be finite and
   positive; TorchSim skips GPU memory estimation and autotuned
   ``num_placements`` / BO batch sizes are derived from it. When ``None``,
   workload autotune writes the probed scaler
   onto the resolved config so later BO batches and saturation steps reuse it
   instead of re-estimating.

``autobatcher_max_atoms_to_try``
   **Type:** ``int | None`` · **Default:** ``None``

   Cap on system size used during TorchSim memory-estimation probes. When ``None``,
   Metalsurfer computes a conservative per-call cap from the current workload.

Post-relaxation validation
~~~~~~~~~~~~~~~~~~~~~~~~~~

``min_interatomic_distance``
   **Type:** ``float`` · **Default:** ``0.5`` (Å)

   Reject relaxed structures with any pair of atoms closer than this distance
   (clash filter after optimization).

``max_force_convergence``
   **Type:** ``float`` · **Default:** ``0.05`` (eV/Å)

   Reject structures whose maximum force remains above this threshold after
   relaxation (failed optimization filter). Must be ``>= fmax`` (passing
   ``fmax > max_force_convergence`` raises ``ValueError``); raise both when
   intentionally accepting softer convergence.

``binding_distance_threshold``
   **Type:** ``float`` · **Default:** ``4.0`` (Å)

   Post-optimization desorption check: reject if the minimum adsorbate–surface
   interatomic distance exceeds this threshold. Skipped when
   ``skip_desorption_check=True``.

``skip_desorption_check``
   **Type:** ``bool`` · **Default:** ``False``

   Disable the post-relaxation adsorbate–surface distance validation. Use when
   legitimate bound states sit at unusually large distances or for debugging.

``enable_dissociative_placement``
   **Type:** ``bool`` · **Default:** ``False``

   Preferred gate for dissociative wall hollow/bridge site-pair initial
   placements of homonuclear diatomics on any material (e.g. H₂ → 2H). Void /
   pore sites are never paired. Pair with ``skip_topology_check=True`` when
   fragmented post-relax states must pass connectivity filters. Descriptor
   ``fragment_positions`` support replay but are omitted from BO feature
   vectors.

``skip_topology_check``
   **Type:** ``bool`` · **Default:** ``False``

   Disables post-relaxation molecular connectivity / decomposition checks so
   fragmented adsorbates can be retained. Does **not** enable dissociative
   placement—set ``enable_dissociative_placement=True`` for hollow/site-pair
   initial placements. Reference energies remain the isolated molecule;
   positive :math:`E_\mathrm{ads}` can result after dissociation.

``connectivity_multiplier``
   **Type:** ``float`` · **Default:** ``1.3``

   Covalent-contact cutoff: bonded when
   ``d <= multiplier × (r_i + r_j)``, clear when ``d`` is strictly greater.
   Shared by intramolecular connectivity and adsorbate–adsorbate fusion
   (clash descent, n-tuplet packing, occupancy sigma). The default is
   intentionally lenient so stabilizing lateral contacts outside the covalent
   shell remain allowed. Predictive ``sigma`` peaks just outside this cutoff
   and returns to 1 at twice the value. In-plane site occupancy still uses
   ``min_adsorbate_separation``.

``max_adsorption_energy``
   **Type:** ``float`` · **Default:** ``5.0`` (eV)

   Reject configurations with adsorption energy above this cap (unphysical or
   poorly converged states).

Deduplication
~~~~~~~~~~~~~

``energy_dedup_threshold``
   **Type:** ``float`` · **Default:** ``0.05`` (eV)

   Treat two surviving configurations as duplicates when their adsorption energies
   differ by less than this value. Dedup sorts by energy (lowest wins) and only
   compares placements inside this window.

``rmsd_dedup_threshold``
   **Type:** ``float`` · **Default:** ``0.35`` (Å)

   Local-pose RMSD for structural deduplication among placements inside
   ``energy_dedup_threshold``. Uniqueness is the trailing adsorbate
   (``len(slab)`` prefix), not prior coverage and not which site it occupies:
   the same geometry translated across the terrace, or into another periodic
   image, is one pose. Each adsorbate is unwrapped into a single image and
   centred; atoms of one element are then matched without rotation. When the
   adsorbate has at least two heavy atoms, hydrogens are left out of that
   match. For monoatomic adsorbates, deduplication compares per-element sorted
   nearest-substrate coordination distances so distinct binding sites (e.g.
   atop vs hollow or multi-element alloy sites) remain distinct. The same value
   is the gas-phase conformer dedup distance (Kabsch RMSD on every atom). A
   turned pose whose atoms move by more than this distance stays distinct.

Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~

Used by :func:`~metalsurfer.run_adsorption_bo` and
:func:`~metalsurfer.run_saturation_bo` (and YAML ``campaign: adsorption_bo`` /
``saturation_bo``). Those entry points select BO mode; nested ``bo`` /
``bo.transfer`` fields below are hyperparameters only. Flat ``bo_*`` /
``bo_transfer_*`` constructor and YAML keys are rejected.

``bo``
    **Type:** :class:`~metalsurfer.BOConfig` · **Default:** ``BOConfig()``

    Nested Bayesian hyperparameters. Use ``config.bo.*`` in Python; YAML must
    use a nested ``bo:`` / ``bo.transfer:`` block.

``bo.transfer``
    **Type:** :class:`~metalsurfer.BOTransferConfig` · **Default:** ``BOTransferConfig()``

    Nested transfer-learning hyperparameters for ``run_saturation_bo``. Documented
    field-by-field below (``bo.transfer.*``).

``bo.initial_random``
   **Type:** ``int | None`` · **Default:** ``None``

   Number of placements evaluated in the initial random batch before surrogate-guided
   acquisition. When ``None``, autotunes to GPU parallel capacity.

``bo.initial_sampling``
   **Type:** ``Literal["random", "spread", "spread_xyz", "stratified"]`` · **Default:** ``"spread_xyz"``

   Strategy for selecting the initial random batch. ``"spread_xyz"`` uses
   farthest-point sampling on the Cartesian COM feature columns (``x``, ``y``,
   ``z`` from ``x_abs``/``y_abs``/``z_abs`` in FEATURE_NAMES).

``bo.batch_size``
   **Type:** ``int | None`` · **Default:** ``None``

   Placements per acquisition batch after the initial random phase. When ``None``,
   autotunes to GPU capacity.

``bo.total_batches``
   **Type:** ``int`` · **Default:** ``18``

   Number of **acquisition batches** after the initial random batch—not total
   evaluations. Total BO evaluations (once autotune resolves) is
   ``bo.initial_random + bo.total_batches * bo.batch_size`` (see
   :func:`~metalsurfer.config.resolved_bo_eval_budget`).

``bo.ucb_kappa``
   **Type:** ``float`` · **Default:** ``1.96``

   Exploration parameter for **LCB** acquisition only (``bo.acquisition="lcb"``).
   Must be finite and non-negative. Ignored for ``"ei"`` and ``"pi"``.

``bo.acquisition``
   **Type:** ``Literal["lcb", "ei", "pi"]`` · **Default:** ``"ei"``

   Acquisition function: lower confidence bound, expected improvement, or
   probability of improvement.

``bo.acquisition_xi``
   **Type:** ``float`` · **Default:** ``0.01`` (eV)

   Exploration jitter :math:`\xi \ge 0` subtracted from the incumbent energy in
   expected improvement (``"ei"``) and probability of improvement (``"pi"``).
   Ignored for ``"lcb"``.

``bo.surrogate``
   **Type:** ``Literal["random_forest", "extra_trees", "gradient_boost", "ridge", "gaussian_process", "ensemble"]`` · **Default:** ``"gradient_boost"``

   Surrogate regressor mapping placement geometry features to adsorption energy.
   Orientations embed unit quaternions via the antipodal-invariant rotation-matrix
   map :math:`\tfrac{1}{2}\operatorname{vec}(R(q))`. ``"gaussian_process"`` does
   not support sample weights and is incompatible with an explicit
   ``bo.transfer.enabled=True`` (omitting ``bo.transfer`` when selecting
   ``"gaussian_process"`` automatically disables transfer; GP is also omitted
   from ``"ensemble"`` when sample weights are passed). Transfer-capable
   surrogates are ``random_forest``, ``extra_trees``, ``gradient_boost``,
   ``ridge``, and ``ensemble``.

``bo.n_estimators``
   **Type:** ``int`` · **Default:** ``100``

   Number of estimators (or boosting iterations) for tree-based surrogates
   (``random_forest``, ``extra_trees``, ``gradient_boost``) and ensemble members;
   ignored by ``ridge`` and ``gaussian_process``.

``bo.candidate_pool_size``
   **Type:** ``int | None`` · **Default:** ``None``

   Cap on the number of unexecuted placement specs considered during each
   acquisition step. When ``None``, the enumerated placement capacity is capped
   at ``max(2500, 4 * resolved_bo_eval_budget * poses_per_eval)`` (where
   ``poses_per_eval`` is ``1`` for standard BO and
   ``saturation_molecules_per_step`` for joint n-tuplet BO). If capacity is
   ``<= 0``, the BO step fails with an empty-pool outcome instead of inventing
   a synthetic pool size.

``bo.include_failure_negatives``
   **Type:** ``bool`` · **Default:** ``True``

   Train the surrogate on failed placements (generation, optimization, validation)
   using penalty energies so the model learns to avoid bad regions.

``bo.failure_penalty_default``
   **Type:** ``float`` · **Default:** ``10.0`` (eV)

   Penalty energy assigned to failed placements when ``bo.include_failure_negatives``
   is ``True``.

``bo.failure_penalty_overrides``
    **Type:** ``dict[str, float]`` · **Default:** ``{"generation": 18.0, "optimization": 20.0, "validation": 14.0, "energy_cap": 12.0, "filter": 11.0}``

    Override penalty energies by failure stage (``"generation"``, ``"optimization"``,
    ``"validation"``, ``"energy_cap"``, ``"filter"``) or by generation reason token
    (e.g. ``"too_close"``, ``"vdw_overlap"``, ``"empty_adsorbate"``,
    ``"empty_geometry"``, ``"insufficient_contact_atoms"``,
    ``"contact_distance_variance_too_high"``).

``bo.transfer.enabled``
   **Type:** ``bool`` · **Default:** ``True``

   Reuse observations from prior saturation steps when running
   ``run_saturation_bo``. Requires a surrogate that supports sample weights
   (omitting ``bo.transfer``, passing ``transfer=None``, or passing an explicit
   default ``BOTransferConfig()`` on ``BOConfig(surrogate="gaussian_process")``
   auto-disables transfer; passing an explicit ``enabled=True`` or non-default
   transfer overrides raises ``ValueError``).

``bo.transfer.mode``
   **Type:** ``Literal["weighted", "cumulative_refit"]`` · **Default:** ``"weighted"``

   ``"weighted"`` downweights prior-step rows; ``"cumulative_refit"`` refits on the
   union of prior and current observations.

``bo.transfer.min_step_observations``
   **Type:** ``int`` · **Default:** ``5``

   Minimum current-step observations before prior-step transfer weights apply.

``bo.transfer.weight_cap``
   **Type:** ``float`` · **Default:** ``0.35``

   Maximum fraction (in ``[0, 1)``) of total training weight contributed by
   transferred prior-step observations in both weighted transfer and cumulative
   refit (small prior pools are never amplified).

``bo.transfer.similarity_lengthscale``
   **Type:** ``float`` · **Default:** ``4.0``

   Length scale for gating prior rows by feature-space similarity to
   current-step observed placements.

``bo.transfer.min_similarity``
   **Type:** ``float`` · **Default:** ``0.05``

   Minimum similarity score for a prior observation to receive non-zero transfer
   weight.

``bo.transfer.trust_patience``
    **Type:** ``int`` · **Default:** ``2``

    Consecutive acquisition rounds with high transfer-model residual error
    (relative to the baseline) before transfer is disabled.

``bo.transfer.mae_tolerance``
    **Type:** ``float`` · **Default:** ``0.05`` (eV)

    Maximum tolerated *increase* in the transfer-model MAE over the baseline
    surrogate, measured out-of-fold on current-step observations. When the
    degradation exceeds this tolerance, the round counts as bad; repeated bad
    rounds disable transfer (see ``bo.transfer.trust_patience``).

``bo.transfer.exploration_fraction``
   **Type:** ``float`` · **Default:** ``0.2``

   Fraction of each transfer-active BO batch reserved for random unexplored
   picks rather than pure acquisition.

``bo.transfer.proximity_lengthscale``
   **Type:** ``float`` · **Default:** ``1.0``

   Feature-space decay length for ``cumulative_refit`` proximity weighting:
   prior rows close to already-executed current-step placements receive weights
   near ``1.0``, while distant rows decay toward ``bo.transfer.proximity_floor``.

``bo.transfer.proximity_floor``
   **Type:** ``float`` · **Default:** ``0.0``

   Minimum sample weight for prior rows after proximity decay.

``bo.transfer.prior_step_window``
   **Type:** ``int | None`` · **Default:** ``2``

   Number of most recent prior saturation steps whose BO memories are eligible for
   transfer. ``None`` uses all prior steps.

``bo.transfer.recency_lengthscale``
   **Type:** ``float`` · **Default:** ``4.0``

   Exponential decay vs step age within the transfer window (``0`` = most recent
   prior step).

Saturation
~~~~~~~~~~

Saturation behavior is enabled by calling :func:`~metalsurfer.run_saturation` or
:func:`~metalsurfer.run_saturation_bo`. Fields prefixed with ``saturation_`` tune
loop behavior, reservoir ranking, and I/O.

``multi_molecule_saturation``
   **Type:** ``bool`` · **Default:** ``False``

   Competitive adsorption: all loaded adsorbates compete each step; lowest
   :math:`\Omega` wins.

``saturation_temperature``
   **Type:** ``float`` · **Default:** ``298.15`` (K)

   Reservoir T for
   :math:`\Omega = E_\mathrm{ads} - k_B T \ln(a_i p / p^\circ)`.
   Not ``boltzmann_temperature``. Stored energies stay electronic
   :math:`E_\mathrm{ads}`.

``saturation_pressure``
   **Type:** ``float`` · **Default:** ``1.0`` (bar)

   Reservoir pressure (:math:`p^\circ = 1` bar). If activities already encode
   :math:`p_i / p^\circ`, leave at ``1.0``.

``saturation_activities``
   **Type:** ``tuple[float, ...] | None`` · **Default:** ``None``

   Dimensionless activities parallel to the molecule list (``None`` → all
   :math:`a_i = 1`). Length checked at saturation start.

``saturation_omega_shift``
   **Type:** ``float | tuple[float, ...] | None`` · **Default:** ``None``

   Per-species ranking offset :math:`\delta` (eV). Ranking uses
   :math:`\Omega' = \Omega - \delta` so a slightly positive :math:`\Omega`
   can still commit. A scalar broadcasts; a sequence is parallel to the
   molecule list (length checked at saturation start). ``None`` / ``0``
   leave ranking unchanged.

``saturation_save_all_placements``
   **Type:** ``bool`` · **Default:** ``True``

   Write every validated placement per step under ``step_{NNN}_placements/`` and
   ``saturation_placements_detailed.csv``. Set ``False`` on large runs to persist
   only per-step best structures.

``save_benchmark_dataset``
   **Type:** ``bool`` · **Default:** ``False``

   Flatten all saturation-step placements into ``adsorption_energies_detailed.csv``
   for benchmarking or ML dataset export.

``export_placement_provenance``
   **Type:** ``bool`` · **Default:** ``False``

   Control richness of detailed result CSVs. Default lean rows keep identity,
   the eight ML feature columns (absolute initial pose + ``conformer_index`` +
   quaternion), energies, and ``context_hash``. Set ``True`` to also write
   ``initial_*`` pre-relax placement provenance (site, orientation, fragment
   positions, …) and full ``ctx_*`` computation settings. These provenance
   fields describe the **initial** placement, not the relaxed geometry
   (relaxed structures remain in XYZ/POSCAR).

``saturation_discard_topology_rearrangements``
   **Type:** ``bool`` · **Default:** ``True``

   Before advancing to the next step, discard candidates whose full adsorbate pool
   fails a connectivity-only fragment-count check (inter-adsorbate coupling or
   unexpected splitting). Set ``False`` to disable only that cross-adsorbate
   fragment-count check (per-adsorbate ``check_decomposition`` still runs unless
   ``skip_topology_check=True``, and ranking still uses :math:`\Omega` /
   :math:`\Omega_\mathrm{tuplet}`). Also skipped when ``skip_topology_check=True``.

``saturation_max_steps``
   **Type:** ``int | None`` · **Default:** ``None``

   Hard cap on loop depth. ``None`` runs until empty commit,
   :math:`\Omega \ge 0`, or no valid placements.

``saturation_molecules_per_step``
   **Type:** ``int`` · **Default:** ``1``

   Adsorbates placed per step (``1`` = sequential). Larger values enable
   n-tuplet mode: each trial is one exact-*n* clash-free config, TorchSim
   relaxes all members together, and the step commits the best binding pack
   (no single-adsorbate screen, no partial / single-winner fallback).
   Overlapping packs are rejected when ``placement_clash_descent`` is off.
   With ``multi_molecule_saturation``, every species composition of size *n*
   is enumerated; joint-config shares fund each species' pure pack first,
   then mixed packs (largest-remainder; a short ``num_placements`` can leave
   mixtures unfunded). Valid packs are ranked by
   :math:`\Omega_\mathrm{tuplet}` (joint BO is single-species only).
   Committed rows store per-molecule :math:`E_\mathrm{ads}`
   (:math:`E_\mathrm{ads,total}/n`); stop uses
   :math:`\Omega_\mathrm{tuplet}`. Empty commits are unbound finals.
   After autotuning, ``num_placements``, ``bo.initial_random``, and
   ``bo.batch_size`` are divided by this value (joint-config counts).

Reproducibility, strictness, and I/O
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``seed``
   **Type:** ``int`` · **Default:** ``42``

   Master random seed for conformer generation, placement sampling, and BO stochastic
   choices. Thread through the same config object used for prep and campaigns.

``fail_on_missing_reference``
   **Type:** ``bool`` · **Default:** ``False``

   Raise instead of skipping a molecule when an isolated reference energy is
   missing. Binding and saturation share this rule in the shared screening
   prepare path (``ValueError`` when ``True``, soft ``ReferenceFailure`` /
   skip when ``False``).

``fail_on_conformer_failure``
   **Type:** ``bool`` · **Default:** ``False``

   Raise instead of skipping a molecule when conformer generation fails.

``debug_write_initial_placements``
   **Type:** ``bool`` · **Default:** ``False``

   Write pre-relaxation placement XYZ files alongside optimized structures
   under ``xyz_structures/<molecule>_all/`` as ``initial_{pid:03d}.xyz``
   (binding), ``step{step:02d}_initial_{pid:03d}.xyz`` (saturation), or
   ``step{step:02d}_batch{batch:02d}_initial_{pid:03d}.xyz`` (joint-BO
   saturation).

``debug_write_sites``
   **Type:** ``bool`` · **Default:** ``False``

   Write site overlays under ``xyz_structures/`` with atomic-number-0 markers on
   the substrate: ``sites_plugin.xyz`` (raw plugin vertices) and
   ``sites_final.xyz`` (fingerprint-clustered catalog). Saturation writes one
   pair per molecule/combo and step as ``sites_plugin_{label}_stepNNN.xyz`` /
   ``sites_final_{label}_stepNNN.xyz`` (where ``{label}`` is the molecule name
   in singles mode or ``saturation_molecule_label`` in multi-molecule mode,
   capped at 200 UTF-8 bytes by ``validate_safe_path_label`` / 180 UTF-8 bytes
   for ``saturation_molecule_label``).

``write_vasp_inputs``
   **Type:** ``bool`` · **Default:** ``False``

   Write POSCAR/INCAR/KPOINTS placement bundles and reference-slab POSCAR files.
   XYZ and CSV outputs are always written regardless of this flag.

``vasp_encut``
   **Type:** ``int`` · **Default:** ``400`` (eV)

   VASP ``ENCUT`` when ``write_vasp_inputs=True``.

``vasp_ediff``
   **Type:** ``float`` · **Default:** ``1e-6`` (eV)

   VASP ``EDIFF`` when ``write_vasp_inputs=True``.

``vasp_ediffg``
   **Type:** ``float`` · **Default:** ``-0.02`` (eV/Å)

   VASP ``EDIFFG`` when ``write_vasp_inputs=True``.

``vasp_nsw``
   **Type:** ``int`` · **Default:** ``100``

   VASP ``NSW`` when ``write_vasp_inputs=True``.

``vasp_kpoints``
   **Type:** ``tuple[int, int, int]`` · **Default:** ``(4, 4, 1)``

   Monkhorst-Pack k-point grid written to KPOINTS when ``write_vasp_inputs=True``.

Helper functions
----------------

.. autofunction:: metalsurfer.config.resolved_bo_eval_budget

.. autofunction:: metalsurfer.config.bo_eval_schedule

Nested BO types
---------------

.. autoclass:: metalsurfer.BOConfig
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.BOTransferConfig
   :members:
   :undoc-members:

Site plugin identifiers
-----------------------

Canonical site-generator and side-policy identifiers shared across configuration
and placement live in :mod:`metalsurfer.site_plugin_ids`:

- ``SITE_GENERATORS``: ``("rolling_probe", "voronoi", "topology")``
- ``SIDE_POLICY_OPTIONS``: ``("all", "positive", "negative")``
- ``PLUGIN_ALLOWED_MATERIALS``: mapping each generator ID to its supported
  ``material_type`` values.
