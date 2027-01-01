Architecture
============

Technical overview of Metalsurfer's data flow, module boundaries, and design
decisions. Config recipes: :doc:`configuration`. Substrate prep:
:doc:`surface_engineering`. Typed dataclasses: :doc:`../api/models`.

.. toctree::
   :maxdepth: 1
   :caption: Deep dives

   architecture_sites_placement
   architecture_relaxation_bo
   architecture_outputs

The three views that matter
---------------------------

Three separations govern almost every boundary in the codebase:

1. **Substrate vs covered slab** — under saturation, ``base_slab_for_sites``
   (the bare substrate prefix) feeds site enumeration and substrate-distance
   checks, while the full covered slab (including previously committed
   adsorbates) is occupancy-pruned and relaxed.
2. **Spec vs pose** — ``PlacementSpec`` is a discrete enumeration slot
   (conformer, site index, orientation knobs). Materialization resolves it into
   an absolute :class:`~metalsurfer.models.PlacementPose` /
   ``PlacementDescriptor``; the BO surrogate and ML Schema 4.0 see only the
   8 resolved geometry features, never discrete site IDs.
3. **Prep equilibration vs adsorption freeze** —
   :func:`~metalsurfer.surface_prep.prepare_substrate` equilibrates the clean
   reference substrate and attaches ASE ``FixAtoms`` (default: freeze the whole
   substrate). Campaign APIs read those constraints read-only and never
   re-align, resize, or rewrite freeze masks.

Public API layers
-----------------

Lazy re-exports in ``metalsurfer.__init__`` defer heavy imports until first use:

- **Run-mode APIs** — :func:`~metalsurfer.run_adsorption`,
  :func:`~metalsurfer.run_adsorption_bo` (return
  :class:`~metalsurfer.BindingCampaignResult`),
  :func:`~metalsurfer.run_saturation`, :func:`~metalsurfer.run_saturation_bo`
  (return :class:`~metalsurfer.SaturationCampaignResult`), plus YAML dispatch
  via :func:`~metalsurfer.load_campaign_yaml` +
  :func:`~metalsurfer.run_campaign`. BO mode is chosen by entry point (or YAML
  ``campaign: *_bo``), not a config flag.
- **Surface preparation** — :func:`~metalsurfer.surface_prep.prepare_substrate`,
  ``finalize_substrate``, ``relax_substrate``,
  ``resize_substrate_for_molecule``, and building blocks in
  ``metalsurfer.surface_prep`` (:doc:`../api/surface_prep`).
- **Mid-level workflow APIs** — ``process_molecule``,
  ``process_molecule_bayesian`` (returning ``MoleculeScreenOutcome`` with
  stage-typed ``failure_summary``), ``run_saturation_screening``, and
  ``calculate_reference_energies`` in ``metalsurfer.workflow``.
- **Placement & infrastructure** — root re-exports
  :func:`~metalsurfer.enumerate_placement_specs` and
  :func:`~metalsurfer.generate_placement_from_spec`; lower-level helpers live
  in ``metalsurfer.placement``, ``optimization``, ``filters``, ``io_results``,
  ``ml``, ``symmetry``, and ``conformers``.

End-to-end computational flow
-----------------------------

1. **Surface preparation** — build from Materials Project bulk or load ASE
   ``Atoms``; optionally equilibrate, alloy, deposit adatoms, resize, and
   attach ``FixAtoms`` (:doc:`surface_engineering`).
2. **Reference energies** —

   .. math::

      E_\mathrm{ads} = E_\mathrm{adsorbate+slab} - E_\mathrm{slab} - E_\mathrm{molecule}

   Saturation refreshes ``E_slab`` each step (``slab_energy_override``).
   ``E_molecule`` is the lowest relaxed conformer energy (batched TorchSim
   MLIP optimization with per-SMILES ASE ``LBFGS`` fallback on batch-length
   mismatch, or ASE ``LBFGS`` for non-TorchSim calculators) or UMA
   ``atom_refs`` for single atoms (``workflow/reference.py``). Clean-slab
   energy must be finite and non-zero. Neutral single atoms receive Hund's-rule
   ground-state spins (and ``O2``/``S2`` triplet); pre-optimized conformer
   packs are cached on :class:`~metalsurfer.ReferenceEnergies`
   (``conformer_packs``) for placement reuse.
3. **Conformer generation** — RDKit embed + MMFF, optional MLIP scoring via
   ``batch_static``, RMSD/energy dedup, and optional Boltzmann conformer prior
   (``conformer_weighting`` / ``boltzmann_temperature``).
4. **Site detection & placement** — orientation-aware site catalog, occupancy
   pruning, stratified ``PlacementSpec`` sampling, feasible height solving,
   and distance/clash recovery (:doc:`architecture_sites_placement`).
5. **Batched MLIP relaxation** — TorchSim ``ts.optimize()`` with inflight GPU
   auto-batching and optional BO loop / saturation transfer
   (:doc:`architecture_relaxation_bo`).
6. **Validation & filtering** — per-candidate force/energy/desorption checks,
   topology decomposition guard, and MST-unwrapped dedup
   (:doc:`architecture_relaxation_bo`).
7. **Persistence & ML export** — atomic CSV/XYZ/VASP/metadata writes with
   POSIX locking and ML Schema 4.0 features (:doc:`architecture_outputs`).

.. list-table:: Campaign routing
   :header-rows: 1
   :widths: 30 18 52

   * - API
     - ``molecules``
     - Dispatch path
   * - ``run_adsorption`` / ``_bo``
     - CSV or list
     - ``campaigns._run_binding_campaign`` → ``process_molecule`` / ``_bayesian``
   * - ``run_saturation`` / ``_bo``
     - CSV or list
     - ``workflow.run_saturation_screening`` (``bo_enabled`` from entry point)

Module layout
-------------

.. code-block:: text

   metalsurfer/
   ├── campaigns.py          # run_adsorption, run_adsorption_bo, run_campaign, ...
   ├── campaign_schema.py    # YAML schema for load_campaign_yaml / run_campaign
   ├── config.py             # AdsorptionConfig + nested BOConfig / BOTransferConfig
   ├── conformers.py         # SMILES → conformers
   ├── exceptions.py         # typed exception hierarchy
   ├── filters.py            # decomposition / desorption / duplicate filtering
   ├── io_results.py         # CSV, XYZ, optional VASP I/O, metadata, locking
   ├── result_paths.py       # canonical results_{surface_type}/ path helpers
   ├── reporting.py          # typed FailureSummary formatting
   ├── models.py             # typed result & pose dataclasses
   ├── site_plugin_ids.py    # site_generator ↔ material_type matrix
   ├── symmetry.py           # spglib-based symmetry analysis
   ├── optimization/         # MLIP setup, TorchSim batched relaxation & probing
   ├── surface_prep/         # Substrate, prepare_substrate, freeze, slab/alloy/adatom
   ├── ml/                   # features, Schema 4.0, regression; bayesian/ (surrogate, acquisition, transfer)
   ├── placement/            # site_* plugins, occupancy, policy, orientation, clash, pose/, dissociative, generators
   └── workflow/             # core, bayesian, saturation, joint_tuplet, composite, placement_fill, reference, shared

Comparison with AdsorbML and BOSS
---------------------------------

- **AdsorbML** (Ulyssi et al., *npj Comput. Mater.* 2023) ranks heuristic/random
  placements with ML and runs DFT for final energies. Metalsurfer uses an MLIP
  end-to-end with orientation-aware discrete placement, TorchSim inflight
  batching, and multi-step saturation with BO transfer. Export Metalsurfer
  structures to external DFT when publication DFT energies are required.
- **BOSS** (Todorović & Rinke) runs continuous GP-BO over low-dimensional
  building-block DoF under a DFT budget. Metalsurfer searches a discrete
  materialized ``PlacementSpec`` pool with batched MLIP relaxations; prefer
  BOSS for bulky adsorbates with few effective DoF under pure DFT budgets.

Design heuristics
-----------------

- **Many placements, not one pose** — binding energy is the best of a filtered
  sample.
- **Thermodynamic saturation stop** — stop when a step commits nothing, when
  the next adsorption is unbound (``Ω ≥ 0``, or ``Ω_tuplet ≥ 0`` for
  multi-winner steps), or at ``saturation_max_steps`` — not a fixed coverage
  fraction.
- **Rigid substrate by default** — freeze masks come solely from prep
  ``FixAtoms``; ``relax_top_layer=True`` uses height clustering distinct from
  site discovery.
- **Symmetry on bare substrates only** — clean-substrate catalogs use spglib
  symmetry reduction; under coverage, multi-molecule n-tuplets, or substrate
  reconstruction, sampling expands to the full clustered lattice and
  occupancy-prunes occupied sites.
- **Geometry-only ML features** — site indices label enumeration slots;
  surrogates train on materialized absolute poses.

Dependencies
------------

Core: ``numpy``, ``ase``, ``pandas``, ``rdkit``, ``scipy``, ``scikit-learn``,
``spglib``. Optional MLIP: ``torch``, ``torch-sim-atomistic``, FairChem/UMA
(missing optional deps raise ``DependencyMissingError``). Python **3.12+**.
