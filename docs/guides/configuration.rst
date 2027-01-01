Configuration guide
===================

:class:`~metalsurfer.AdsorptionConfig` holds the settings for substrate prep,
screening, Bayesian search, and saturation. This page covers the choices most
users change; every field is listed in :doc:`../api/config`.

What material?
--------------

``material_type`` is required on the substrate (not on
:class:`~metalsurfer.AdsorptionConfig`). Pass it to prep helpers or
:class:`~metalsurfer.surface_prep.Substrate`. It must match the substrate ASE
PBC mask exactly (metalsurfer never rewrites mismatched flags or infers the
type from vacuum gaps):

``slab`` → ``pbc=[True, True, False]``
   Flat or stepped crystal surface (2D). ``side_policy`` (default
   ``positive``) picks the vacuum-richer face; ``negative`` and ``all`` select
   the opposite face or both.

``nanoparticle`` → ``pbc=[False, False, False]``
   Finite cluster. Exterior sites only; ``side_policy`` is ignored.

``porous`` → ``pbc=[True, True, True]``
   Fully periodic framework. Every wall is eligible; ``side_policy`` is
   ignored.

``surface_type`` on ``run_*`` is only the results folder name
(``results_{surface_type}/``).

How many placements?
--------------------

On a production GPU, leave ``num_placements``, ``bo.initial_random``, and
``bo.batch_size`` unset (``None``) so Metalsurfer sizes batches from available
GPU memory (nest BO fields under ``bo:``; flat ``bo_*`` keys are rejected).
Demos and CI use small explicit integers. If a run OOMs, raise
``autobatcher_max_memory_padding`` (default ``0.5``) for more headroom.

A molecule that can split (e.g. H₂)
------------------------------------

.. code-block:: python

   from metalsurfer import AdsorptionConfig

   config = AdsorptionConfig(
       enable_dissociative_placement=True,
       skip_topology_check=True,
       seed=42,
   )

- ``enable_dissociative_placement=True`` — place homonuclear diatomics across
  hollow/bridge wall site pairs so atoms can separate on the surface.
- ``skip_topology_check=True`` — keep relaxed structures even after bond
  cleavage.

The reference energy stays the isolated molecule, so :math:`E_\mathrm{ads}` can
be positive if dissociation is unfavorable. See
``examples/h2_ru_slab_binding_energy.py``.

Settings people mix up
----------------------

- Raising ``fmax`` above ``max_force_convergence`` raises ``ValueError`` —
  raise both together when accepting looser convergence.
- ``bo.total_batches`` counts acquisition **batches**, not total evaluations.
- Bayesian mode is selected by calling ``run_*_bo`` (or YAML ``campaign: *_bo``),
  not a config flag like ``bo_enabled``.
- CSV exports are lean by default; set ``export_placement_provenance=True`` for
  full intent and settings columns. Reloading a lean row requires pose, energy,
  and identity columns (partial ``ctx_*`` / ``initial_*`` sets raise).

Where molecules sit
-------------------

Leave ``site_generator="auto"``: exact rolling-probe wall contacts on slabs and
nanoparticles, composed with 3D Voronoi free-volume pore centres in porous
frameworks (toggle voids via ``site_include_voids``). Tune probe accessibility
with ``site_probe_radius`` (default ``1.0`` Å), co-tangency shell merging with
``site_contact_tolerance`` (default ``0.12`` Å), and void clearance with
``site_void_min_clearance`` (default ``None``, auto-adapted to adsorbate size
with a ``1.5`` Å standalone baseline). Explicit ``"rolling_probe"``,
``"voronoi"``, or ``"topology"`` plugins are also available (:doc:`architecture`).

Tuning site enumeration and placement by substrate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Defaults work out of the box across most substrates and adsorbates (monoatomics,
heteronuclear linears like CO/NO/HCN with both poles sampled, multi-binders,
and dissociative diatomics). Tune for specific chemistries as follows:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Substrate / adsorbate
     - Recommended knobs
   * - Flat, stepped, or oxide slab
     - Defaults (``site_generator="auto"``, ``side_policy="positive"``). Lower
       ``site_probe_radius`` (e.g. ``0.7–0.8`` Å) for tighter crevices; raise
       ``site_contact_tolerance`` slightly to merge distorted 4-fold hollows.
   * - 2D monolayer (graphene, MoS₂)
     - ``material_type="slab"`` with ``side_policy="all"`` to sample both faces
       symmetrically (or ``"positive"`` for one face).
   * - Nanoparticle, cluster, or nanotube
     - ``material_type="nanoparticle"`` (``pbc=[False, False, False]``).
       Exterior sites, dents, and open interiors are found automatically.
   * - Microporous zeolite / MOF
     - Keep ``site_void_min_clearance=None`` so small guests (H₂, CO, CO₂)
       unlock ``1.0–1.4`` Å pores while bulky guests skip narrow pockets. Pass
       a float to override verbatim, or ``site_include_voids=False`` for walls
       only. For mesopores (diameter > 8 Å), raise ``binding_distance_threshold``.
   * - Bulky, bidentate, or tagged adsorbate
     - Multi-binder molecules cycle heteroatoms automatically; CO/NO/HCN sample
       both poles. Add SMILES atom-map tags (``[C:1]#O``, ``[O:1]``) to restrict
       binder-down atoms. Set ``flat_aromatic_parallel_fraction`` to a float
       (e.g. ``0.8``) to override adaptive parallel weighting.
   * - Crowded / saturated surface
     - Leave ``placement_x_range=None`` / ``placement_y_range=None`` so clash
       descent auto-scales lateral travel to the adsorbate footprint; pass
       ``(lo, hi)`` to cap or pin motion. Adjust ``min_adsorbate_separation``
       and ``occupancy_footprint_scale`` for packing density.

How a starting pose is accepted
-------------------------------

A pose is kept when every adsorbate–surface pair clears the covalent floor
``max(min_initial_distance, covalent_sum * min_contact_ratio)`` (defaults
``1.5`` Å and ``0.8``). Near-misses are recovered automatically
(``placement_distance_recovery=True``) via one analytic height nudge followed
by rigid-body clash descent.

- **Packing & range:** Adjust ``min_contact_ratio`` / ``min_initial_distance``
  for tighter or looser clearance, and set ``max_initial_distance`` (Å) to drop
  starts that sit too high.
- **Van der Waals clashes:** ``reject_vdw_overlaps=True`` enforces tabulated
  vdW radii scaled by ``vdw_overlap_scale`` (default ``1.0``). Combining it
  with ``strict_initial_placement=True`` requires raising
  ``max_closest_approach`` above typical metal–adsorbate vdW sums (~3.3 Å) or
  lowering ``vdw_overlap_scale``.
- **Contact gates:** ``strict_initial_placement=True`` requires a pair within
  ``max_closest_approach`` (``3.0`` Å) and at least ``min_contact_atoms`` pairs
  within ``contact_covalent_scale * (r_i + r_j)`` (default ``1.35``);
  ``require_multiple_contact=True`` asks for two or more contacts at similar
  distances (useful for flat or chelating adsorbates).
- **Lateral bounds & orientation:** ``placement_x_range=None`` /
  ``placement_y_range=None`` auto-scale clash-descent bounds (explicit tuples
  cap motion; ``placement_distance_recovery=False`` disables recovery). Leave
  ``flat_aromatic_parallel_fraction=None`` for ``adaptive_parallel_fraction``
  or pass a float in ``[0, 1]``; SMILES atom-map tags (``[O:1]``) restrict
  binder-down atoms.

How long a Bayesian search runs
-------------------------------

Total placement evaluations after batch sizes resolve:

.. code-block:: text

   bo.initial_random + bo.total_batches * bo.batch_size

``bo.total_batches`` counts acquisition batches after the initial random batch
(e.g. ~300 evals at size 16 → ``bo.total_batches = (300 - 16) // 16``).
:func:`~metalsurfer.config.resolved_bo_eval_budget` returns the resolved total.

Nest BO settings under ``bo`` / ``bo.transfer`` (flat ``bo_*`` keys are
rejected):

.. code-block:: python

   from metalsurfer import AdsorptionConfig, BOConfig, BOTransferConfig

   config = AdsorptionConfig(
       bo=BOConfig(
           initial_random=16,
           batch_size=16,
           total_batches=18,
           transfer=BOTransferConfig(enabled=True),
       ),
   )

In YAML:

.. code-block:: yaml

   config:
     bo:
       initial_random: 16
       batch_size: 16
       total_batches: 18
       transfer:
         enabled: true

Call :func:`~metalsurfer.run_adsorption_bo` or
:func:`~metalsurfer.run_saturation_bo` (or YAML ``campaign: adsorption_bo`` /
``saturation_bo``). In saturation, this budget runs per coverage step. See
:doc:`yaml_campaigns` and :doc:`../api/campaigns`.

Covering a surface
------------------

:func:`~metalsurfer.run_saturation` and :func:`~metalsurfer.run_saturation_bo`
screen the current slab, commit binding placement(s), and repeat. Ranking and
stopping use

.. math::

   \Omega = E_\mathrm{ads} - k_B T \ln(a_i p / p^\circ)

(SATP defaults: ``298.15`` K, ``1`` bar, activity ``1`` → :math:`\Omega = E_\mathrm{ads}`).
Steps commit while :math:`\Omega < 0` and stop when unbound, the pool empties,
or ``saturation_max_steps`` is reached. Stored energies stay :math:`E_\mathrm{ads}`.

- **Sequential** (default): each molecule saturates the clean slab in turn.
- **Competitive** (``multi_molecule_saturation=True``): all molecules compete
  every step; lowest :math:`\Omega` advances the surface (ignored for a single
  molecule).
- **n-tuplet** (``saturation_molecules_per_step > 1``): each trial packs and
  jointly relaxes *n* adsorbates together; stored ``energy_adsorption`` is per
  molecule and stopping uses :math:`\Omega_\mathrm{tuplet}`. Joint BO is
  single-species only.
- **BO transfer** (``run_saturation_bo``, enabled by default): reuses prior
  evaluations across steps (``bo.transfer.prior_step_window``, default ``2``;
  ``bo.transfer.mode="weighted"``). New poses must stay disconnected from
  existing adsorbates (``connectivity_multiplier``, default ``1.3``).

Use ``saturation_temperature``, ``saturation_pressure``, and
``saturation_activities`` for non-SATP reservoirs, or ``saturation_omega_shift``
(:math:`\delta`, eV) to rank/stop on :math:`\Omega - \delta` without altering
stored energies. Set ``saturation_save_all_placements=False`` to keep only
committed structures. Demo: ``examples/water_oh_rutile_saturation.py``.

Which energy model?
-------------------

Relaxations use FairChem UMA via TorchSim. Defaults: ``model_name="uma-s-1p2"``,
``task_name="oc25"``, ``dispersion="none"``.

- ``model_name`` — checkpoint. Opt-in 1.2.1 checkpoints: ``uma-s-1p2p1`` (same
  heads as 1.2, including ``oc25``), ``uma-s-1p2p1-ft-d4rev`` (``omol`` only;
  dispersion already in labels), and ``uma-s-1p2p1-ft-r2scan`` (``omat`` only;
  not spin-polarized, no isolated-atom references).
- ``task_name`` — energy/force head. ``oc22`` and ``oc25`` require 1.2+; 1.1
  checkpoints use ``oc20``, ``omat``, ``omol``, ``odac``, or ``omc``.
- ``dispersion`` — ``"none"`` or ``"d3"`` (TorchSim DFT-D3(BJ) for base
  ``omat`` PBE or ``ft-r2scan``; ``oc25`` already includes D3 and rejects a
  second correction).

Which relaxed structures are the same?
--------------------------------------

Equivalent poses translated across a periodic surface collapse to one entry.
Deduplication removes site-to-site / periodic translations, matches atoms per
element without rotation, and merges copies within ``energy_dedup_threshold``
(default ``0.05`` eV), keeping the lowest energy. Rotated poses stay distinct.

Relax the surface, or keep a published structure
------------------------------------------------

Prep equilibrates and freezes the substrate before the campaign; during
adsorption only the adsorbate and unfrozen substrate atoms move.

- **Default:** whole substrate frozen after ``ionic_only`` prep.
- **Published / pre-relaxed structure:** set ``slab_relaxation_mode="none"`` so
  ionic positions stay fixed.
- **Partial surface mobility:** pass ``relax_top_layer=True`` to prep (see
  :doc:`surface_engineering`).

Logging
-------

Call :func:`~metalsurfer.configure_logging` at the start of driver scripts to
route ``INFO`` logs to **stdout** (captured in HPC ``.out`` files) with
structured campaign context:

- ``METALSURFER_LOG_LEVEL`` (default: ``INFO``) — root log verbosity
- ``TORCHSIM_LOG_LEVEL`` (default: ``WARNING``) — TorchSim logger verbosity

Contributor logging internals (``log_context``, ``torchsim_output_capture``,
and pytest overrides): :doc:`development`.

Further reading
---------------

- Full parameter list: :doc:`../api/config`
- Substrate prep: :doc:`surface_engineering` and :doc:`../api/surface_prep`
- Campaign entry points: :doc:`../api/campaigns`
- Site plugins and placement internals: :doc:`architecture`
