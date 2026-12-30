Configuration guide
===================

:class:`~metalsurfer.AdsorptionConfig` holds the settings for substrate prep,
screening, Bayesian search, and saturation. This page covers the choices most
people change. Every field is listed in :doc:`../api/config`.

What material?
--------------

``material_type`` is required on the substrate (not on
:class:`~metalsurfer.AdsorptionConfig`). Pass it to prep helpers or
:class:`~metalsurfer.surface_prep.Substrate`. It must match the
substrate ASE PBC mask exactly (metalsurfer does not rewrite mismatched
flags or infer the type from vacuum gaps):

``slab`` → ``pbc=[True, True, False]``
   Flat or stepped crystal surface (2D). ``side_policy`` (default
   ``positive``) picks the vacuum-richer face; ``negative`` and ``all`` are
   the other options.

``nanoparticle`` → ``pbc=[False, False, False]``
   Finite cluster. Exterior sites only; ``side_policy`` is ignored.

``porous`` → ``pbc=[True, True, True]``
   Fully periodic framework. Every wall is eligible; ``side_policy`` is
   ignored.

``surface_type`` on ``run_*`` is only the results folder name
(``results_{surface_type}/``). Physics come from the substrate
``material_type`` and the validated atoms PBC.

How many placements?
--------------------

On a production GPU, leave these unset (``None``):

- ``num_placements`` — standard screening
- ``bo.initial_random``, ``bo.batch_size`` — Bayesian batches (nest under
  ``bo:``; flat ``bo_*`` keys are rejected)

Metalsurfer sizes the batch from available GPU memory. Demos and CI use small
explicit integers instead. If a run runs out of memory, raise
``autobatcher_max_memory_padding`` (default ``0.5``) to leave more headroom.

A molecule that can split (e.g. H₂)
------------------------------------

.. code-block:: python

   config = AdsorptionConfig(
       enable_dissociative_placement=True,
       skip_topology_check=True,
       seed=42,
   )

- ``enable_dissociative_placement=True`` — place H₂ over hollow/bridge site
  pairs so atoms can separate on the surface.
- ``skip_topology_check=True`` — keep the result after relaxation even when
  the molecule has split.

The reference energy is still the isolated molecule, so :math:`E_\mathrm{ads}`
can be positive after dissociation. See
``examples/h2_ru_slab_binding_energy.py``.

Settings people mix up
----------------------

- Raising ``fmax`` above ``max_force_convergence`` raises ``ValueError`` —
  raise ``max_force_convergence`` alongside ``fmax`` when intentionally
  accepting softer convergence.
- ``bo.total_batches`` counts acquisition **batches**, not total evaluations
  (see the Bayesian section below).
- Bayesian mode is chosen by calling ``run_*_bo`` (or YAML ``campaign: *_bo``),
  not by a config flag such as ``bo_enabled``.
- CSV exports are lean by default. Set ``export_placement_provenance=True``
  for full placement and settings columns. Reloading a lean row requires
  pose, energies, and identity columns; a partial ``ctx_*`` /
  ``initial_*`` set raises.

Where molecules sit
-------------------

Leave ``site_generator="auto"``: exact rolling-probe wall contacts on slabs and
nanoparticles, and rolling-probe wall contacts composed with 3D Voronoi
free-volume pore centres in porous frameworks (toggle pore centres with
``site_include_voids``).

Tune probe accessibility with ``site_probe_radius`` (default ``1.0`` Å),
co-tangency shell merging with ``site_contact_tolerance`` (default ``0.12`` Å),
and porous void clearance with ``site_void_min_clearance`` (default ``None``,
auto-adapted to adsorbate size with a ``1.5`` Å standalone baseline).
Explicit ``"rolling_probe"`` (walls only), ``"voronoi"`` (porous voids only),
or ``"topology"`` (fast flat slab / hull mesh) are also available. Details:
:doc:`architecture`.

Tuning site enumeration and placement by substrate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The defaults work out of the box across most substrates (flat/stepped/oxide
slabs, 2D sheets, nanoparticles/nanotubes, and micro-/mesoporous frameworks)
and adsorbates (monoatomics, heteronuclear linears like CO/NO/HCN with both
poles sampled automatically, multi-binder/bidentates, and dissociative
H₂/O₂/halogens). When you need to tune for a specific chemistry:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Substrate / adsorbate
     - Recommended knobs
   * - Flat, stepped, or oxide slab
     - Defaults (``site_generator="auto"``, ``side_policy="positive"``). Lower
       ``site_probe_radius`` (e.g. ``0.7–0.8`` Å) to resolve tighter crevices
       or sub-terrace pockets; raise ``site_contact_tolerance`` slightly to
       merge distorted 4-fold hollows.
   * - 2D monolayer (graphene, MoS₂)
     - Use ``material_type="slab"`` with ``side_policy="all"`` to sample both
       faces symmetrically (or ``"positive"`` for one face).
   * - Nanoparticle, cluster, or nanotube
     - Use ``material_type="nanoparticle"`` (``pbc=[False, False, False]``).
       Exterior sites, dents, and open nanotube interiors are discovered
       automatically by ``rolling_probe``.
   * - Microporous zeolite / MOF
     - Leave ``site_void_min_clearance=None`` so small guests (H₂, CO, CO₂)
       auto-unlock tight ``1.0–1.4`` Å pores while bulky guests skip narrow
       pockets. Set an explicit float to override verbatim, or
       ``site_include_voids=False`` for pore walls only. For large mesopores
       (diameter > 8 Å), raise ``binding_distance_threshold`` so central void
       sites remain within interaction range.
   * - Bulky, bidentate, or tagged adsorbate
     - Multi-binder molecules cycle all heteroatom binders automatically; CO /
       NO / HCN sample both poles automatically. Add SMILES atom-map tags
       (``[C:1]#O``, ``[O:1]``) to restrict binder-down sampling to specific
       atoms. Set ``flat_aromatic_parallel_fraction`` to an explicit float
       (e.g. ``0.8``) to override adaptive parallel weighting directly.
   * - Crowded / saturated surface
     - Leave ``placement_x_range=None`` / ``placement_y_range=None`` so clash
       descent auto-scales lateral travel to the molecule footprint; pass an
       explicit ``(lo, hi)`` (e.g. ``(-0.2, 0.2)`` or ``(0.0, 0.0)``) to cap
       or pin lateral motion verbatim. Adjust ``min_adsorbate_separation`` and
       ``occupancy_footprint_scale`` to tune packing density.

How a starting pose is accepted
-------------------------------

A candidate is placed over a site and kept when every adsorbate–surface pair
clears a covalent floor: the larger of ``min_initial_distance`` (1.5 Å) and
``covalent_sum * min_contact_ratio`` (default ratio 0.8). The 1.5 Å floor
is what limits hydrogen. The ratio grows
with the atoms involved, so it is the limit for typical C, N, O, and metal
pairs. A start that only just misses that window is moved into it
(``placement_distance_recovery=True``): first along the surface normal, then
by a small rigid shift.

Knobs worth changing:

- **Packing.** Raise ``min_contact_ratio`` or ``min_initial_distance`` when
  starts are still overlapping. Lower them when bulky adsorbates are thrown
  out before they can relax.
- **Starts that sit too high.** Set ``max_initial_distance`` (Å) to reject
  poses that begin farther from the surface than that.
- **Van der Waals clashes.** ``reject_vdw_overlaps=True`` adds a second
  reject on tabulated van der Waals radii. ``vdw_overlap_scale`` (default
  1.0) multiplies those radii; values above 1 leave a larger gap. Note that
  combining ``reject_vdw_overlaps=True`` with ``strict_initial_placement=True``
  requires raising ``max_closest_approach`` above typical metal–adsorbate vdW
  sums (~3.3 Å) or lowering ``vdw_overlap_scale``.
- **How the molecule touches.** ``strict_initial_placement=True`` requires
  the closest pair within ``max_closest_approach`` (3.0 Å) and at least
  ``min_contact_atoms`` atoms with
  ``d <= contact_covalent_scale * (r_i + r_j)`` (default scale 1.35).
  ``require_multiple_contact=True`` asks for two or more of those contacts
  at similar distances, which suits flat or chelating adsorbates.
- **Lateral recovery bounds.** ``placement_x_range=None`` and
  ``placement_y_range=None`` (default) auto-scale clash-descent bounds to the
  adsorbate footprint; explicit ``(lo, hi)`` tuples act as hard caps.
  ``placement_distance_recovery=False`` keeps or drops the pose exactly as
  sampled.
- **Which atoms face the surface.** Leave
  ``flat_aromatic_parallel_fraction=None`` (default) so
  ``adaptive_parallel_fraction=True`` chooses parallel vs binder-down ratios
  from molecule chemistry; set an explicit float in ``[0, 1]`` to override
  adaptive mode directly. A SMILES atom-map tag (``[O:1]``) restricts the
  binder-down atoms to the tagged set.

Field details: :doc:`../api/config`.

How long a Bayesian search runs
-------------------------------

Total placement evaluations after batch sizes are resolved::

   bo.initial_random + bo.total_batches * bo.batch_size

``bo.total_batches`` is the number of acquisition batches after the initial
random batch. Example: about 300 evals with batch size 16 and initial random
16 → ``bo.total_batches = (300 - 16) // 16``. After sizes resolve,
:func:`~metalsurfer.config.resolved_bo_eval_budget` returns the total count.

Nest BO settings under ``bo`` / ``bo.transfer`` (flat ``bo_*`` keys are
rejected)::

   from metalsurfer import AdsorptionConfig, BOConfig, BOTransferConfig

   config = AdsorptionConfig(
       bo=BOConfig(
           initial_random=16,
           batch_size=16,
           total_batches=18,
           transfer=BOTransferConfig(enabled=True),
       ),
   )

   # YAML:
   # config:
   #   bo:
   #     initial_random: 16
   #     batch_size: 16
   #     total_batches: 18
   #     transfer:
   #       enabled: true

Call :func:`~metalsurfer.run_adsorption_bo` or
:func:`~metalsurfer.run_saturation_bo` (or YAML ``campaign: adsorption_bo`` /
``saturation_bo``). A saturation run repeats that budget on every coverage
step. How those steps reuse earlier placements is below. See
:doc:`yaml_campaigns` and :doc:`../api/campaigns`.

Covering a surface
------------------

Call :func:`~metalsurfer.run_saturation` or
:func:`~metalsurfer.run_saturation_bo`. Each step screens the current slab,
commits still-binding placements, appends them, and repeats. Ranking and the
stop use

.. math::

   \Omega = E_\mathrm{ads} - k_B T \ln(a_i p / p^\circ)

(defaults 298.15 K, 1 bar, activity 1 → :math:`\Omega = E_\mathrm{ads}`).
A step commits while :math:`\Omega < 0` and stops when the best remaining
placement is unbound, the pool is empty, or ``saturation_max_steps`` is hit.
Stored energies stay :math:`E_\mathrm{ads}`.

- **Sequential** (default): each molecule covers the surface alone, in order.
- **Competitive** (``multi_molecule_saturation=True``): every adsorbate is
  screened each step; lowest :math:`\Omega` wins (ignored for a one-molecule
  list).
- **n-tuplet** (``saturation_molecules_per_step > 1``): each trial places
  exactly *n* adsorbates together (CPU pack + joint TorchSim relax). Stored
  ``energy_adsorption`` is per molecule; the stop uses
  :math:`\Omega_\mathrm{tuplet}`. Joint BO is single-species only. Details:
  :doc:`architecture`.
- **BO transfer** (``run_saturation_bo``, on by default): the next coverage
  step reuses prior evaluations for that molecule
  (``bo.transfer.prior_step_window``, default 2). Leave
  ``bo.transfer.mode="weighted"``. Set ``enabled=False`` to fit each step
  alone. New poses must stay disconnected from adsorbates already on the
  slab (``connectivity_multiplier``, default 1.3).

``saturation_omega_shift`` (:math:`\delta`, eV) ranks/stops on
:math:`\Omega - \delta` without changing stored energies. Positive
:math:`\delta` continues past the default cutoff; negative stops while
adsorption is still favorable. Change ``saturation_temperature`` /
``saturation_pressure`` / ``saturation_activities`` when the reservoir
itself differs. ``saturation_save_all_placements=False`` keeps only the
committed structure each step.

Demo: ``examples/water_oh_rutile_saturation.py``.

Which energy model?
-------------------

Relaxations use FairChem UMA through TorchSim. The library default is
unchanged: ``model_name="uma-s-1p2"``, ``task_name="oc25"``,
``dispersion="none"``.

- ``model_name`` — checkpoint. Opt-in names are ``uma-s-1p2p1`` (same heads
  as 1.2, including ``oc25``), ``uma-s-1p2p1-ft-d4rev`` (``omol`` only;
  dispersion is already in the labels), and ``uma-s-1p2p1-ft-r2scan``
  (``omat`` only, not spin-polarized, no isolated-atom references).
- ``task_name`` — energy/force head. ``oc22`` and ``oc25`` need a 1.2+
  checkpoint. 1.1 checkpoints stay on ``oc20`` (or ``omat``, ``omol``,
  ``odac``, ``omc``).
- ``dispersion`` — ``"none"`` or ``"d3"``. ``"d3"`` is TorchSim DFT-D3(BJ)
  for base ``omat`` (PBE) or the r²SCAN fine-tune. ``oc25`` already includes
  D3 and refuses a second correction.

Which relaxed structures are the same?
--------------------------------------

The same binding pose elsewhere on a periodic surface is one structure.
Dedup removes a site-to-site or periodic-image translation, then matches
atoms of each element with no rotation. The copies must also lie within
``energy_dedup_threshold`` (default 0.05 eV); the lowest energy is kept.
A turned pose stays distinct. Field details: :doc:`../api/config`.

Relax the surface, or keep a published structure
------------------------------------------------

Prep relaxes and freezes the substrate before the campaign. During adsorption,
only the adsorbate and any unfrozen substrate atoms move.

- **Default:** the whole substrate is frozen after prep.
- **Published / pre-relaxed structure:** set
  ``slab_relaxation_mode="none"`` so ionic positions stay fixed:

  .. code-block:: python

     config = AdsorptionConfig(
         slab_relaxation_mode="none",
         seed=42,
     )

- **Partial surface mobility:** ``relax_top_layer=True`` on prep (see
  :doc:`surface_engineering`).

Further reading
---------------

- Full parameter list: :doc:`../api/config`
- Substrate prep: :doc:`surface_engineering` and :doc:`../api/surface_prep`
- Campaign entry points: :doc:`../api/campaigns`
- Site plugins and placement internals: :doc:`architecture`
