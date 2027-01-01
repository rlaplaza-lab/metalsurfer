Architecture
============

Technical reference for data flow, site detection, placement, TorchSim
batching, Bayesian screening, and saturation. Config recipes:
:doc:`configuration`. Substrate prep: :doc:`surface_engineering`. One-page
tree map:
`CORE_SYSTEM_EXPLANATION.md
<https://github.com/rlaplaza-lab/metalsurfer/blob/main/CORE_SYSTEM_EXPLANATION.md>`_.


Public API layers
-----------------

Lazy re-exports in ``metalsurfer.__init__`` load heavy modules on first access.

1. Run-mode APIs
~~~~~~~~~~~~~~~~

- :func:`~metalsurfer.run_adsorption` / :func:`~metalsurfer.run_adsorption_bo`
  — screening; return :class:`~metalsurfer.BindingCampaignResult`.
- :func:`~metalsurfer.run_saturation` / :func:`~metalsurfer.run_saturation_bo`
  — sequential coverage (**requires** ``molecules``); return
  :class:`~metalsurfer.SaturationCampaignResult`.

BO mode is the entry point (or YAML ``campaign: *_bo``), not a config flag.
``AdsorptionConfig.bo`` / ``bo.transfer`` hold hyperparameters only (flat
``bo_*`` keys are rejected). All four take a prepared ``Substrate``,
``molecules``, config, and ``surface_type`` (results folder label).
``material_type`` lives on the substrate. ``save_results=True`` (default)
writes the usual CSVs; ``skip_existing=True`` skips molecules already present
after validating ``context_hash`` against existing CSVs (raising ``ValueError``
on settings mismatch — use a distinct ``surface_type`` or
``skip_existing=False`` to run with different settings).

2. Surface preparation
~~~~~~~~~~~~~~~~~~~~~~

:func:`~metalsurfer.surface_prep.prepare_substrate` builds or loads a structure
with required ``material_type``, equilibrates ionic positions by default via
TorchSim ``ts.optimize()`` (``slab_relaxation_mode="ionic_only"``, with ASE
fallback for plain ASE calculators, non-``FixAtoms`` constraints, or 2D masked
slab cell relaxation), optionally alloys / deposits adatoms (batch-relaxing
adatom variants in one ``ts.optimize()`` call), and attaches ASE ``FixAtoms``
via prep kwargs (default: freeze the entire substrate). Freeze policy is
**prep-only**. For slabs,
``relax_top_layer=True`` clusters heights along the slab normal, peels sparse
decorations and chemically disjoint adsorbate overlayers to locate the top
substrate layer, and frees all atoms within ``top_layer_tolerance`` of or above
that layer (not the stepped site-discovery mask). Empty freeze sets fall back to
freezing the whole substrate. Omitting
``FixAtoms`` is allowed (campaigns warn). See :doc:`../api/surface_prep` and
:doc:`surface_engineering`.

Also: ``finalize_substrate``, ``relax_substrate``,
``resize_substrate_for_molecule``, ``create_slab_from_bulk``,
``create_slab_from_atoms``, ``substitute_alloy``, ``deposit_adatoms``.

3. Mid-level per-molecule APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Import from :mod:`metalsurfer.workflow` (not the package root):

- ``process_molecule`` / ``process_molecule_bayesian`` — require an
  :class:`~metalsurfer.AdsorptionConfig` and return
  :class:`~metalsurfer.workflow.MoleculeScreenOutcome` (``results``,
  optional stage-typed ``failure_summary``, optional BO memory / transfer).
  Campaign-level :class:`~metalsurfer.BindingCampaignResult` and
  :class:`~metalsurfer.SaturationCampaignResult` both store ``failure_summary``
  keyed by molecule name (``dict[str, FailureSummary]``) and expose
  ``format_failure_summary()``.
- :func:`~metalsurfer.workflow.run_saturation_screening` (pass
  ``bo_enabled=True`` for BO steps; campaign APIs set this for you)
- ``calculate_reference_energies``

Internal helpers (``_bootstrap_screening_run``, ``_normalize_molecules_input``,
…) live in ``workflow/shared.py`` and are not part of the stable public
surface.

4. Infrastructure and YAML
~~~~~~~~~~~~~~~~~~~~~~~~~~

Root re-exports a small placement surface:
:func:`~metalsurfer.enumerate_placement_specs` and
:func:`~metalsurfer.generate_placement_from_spec`. Everything else lives in
submodules — import explicitly, for example:

- ``metalsurfer.placement`` — ``generate_placement_from_spec``,
  ``generate_placement_from_pose``, ``calculate_min_distance``,
  ``get_symmetry_aware_sites``, …
- ``metalsurfer.optimization`` — TorchSim / FairChem helpers
- ``metalsurfer.filters``, ``metalsurfer.io_results``, ``metalsurfer.ml``,
  ``metalsurfer.symmetry``, ``metalsurfer.conformers``

YAML campaigns use the root helpers
:func:`~metalsurfer.load_campaign_yaml` + :func:`~metalsurfer.run_campaign`
(``campaign_schema.py`` + ``campaigns.py``).


End-to-end computational flow
-----------------------------

Physical stages across run modes:

1. **Surface preparation** — Materials Project bulk + Miller indices, or
   existing ASE ``Atoms``. Optional alloy, adatoms, supercell expansion.
   Finalize with :func:`~metalsurfer.surface_prep.prepare_substrate` before
   campaign APIs.
2. **Reference energies** —

   .. math::

      E_\mathrm{ads} = E_\mathrm{adsorbate+slab} - E_\mathrm{slab} - E_\mathrm{molecule}

   Saturation refreshes ``E_slab`` each step (``slab_energy_override``).
   ``E_molecule`` is the lowest relaxed conformer energy (batched TorchSim
   MLIP optimization — falling back to per-SMILES ASE ``LBFGS`` if a batched
   call returns a mismatched length — or ASE ``LBFGS`` relaxation + dedup for
   non-TorchSim ASE calculators), or the UMA isolated-atom ``atom_refs`` table
   when the
   adsorbate is a single atom (``workflow/reference.py``). Clean-slab energy
   must be finite and not ~0. Neutral single atoms receive Hund's-rule
   ground-state spins (and ``O2``/``S2`` triplet), and non-PBC nanoparticles
   propagate non-zero adsorbate ``charge`` and open-shell ``spin`` onto
   combined systems even when the bare nanoparticle carries no ``charge``/``spin``
   metadata (periodic substrates remain neutral/untracked). The reference step
   also stores each molecule's pre-optimized conformer
   pack on :class:`~metalsurfer.ReferenceEnergies` (``conformer_packs``) so
   later placement reuses those geometries.
3. **Conformer generation** — RDKit embed + MMFF; MLIP scoring via
   ``batch_static`` when available; dedup by RMSD/energy. The per-conformer
   energies feed the optional Boltzmann conformer prior
   (``conformer_weighting`` / ``boltzmann_temperature``), which allocates
   placement-spec slots in proportion to ``exp(-(E_i - E_min) / (k_B * T))``.
4. **Placement specification** — deterministic ``PlacementSpec`` grid over
   conformer, site, orientation, tilt, azimuth, height. Sites are
   orientation-aware (slab normal, not Cartesian ``z``). See
   `Site detection`_ and `Placement`_ below.
5. **Optimization** — TorchSim / FairChem batched MLIP relaxation
   (`TorchSim batched relaxation`_).
6. **Validation and filtering** — geometry, decomposition, desorption,
   dedup, energy caps (`Validation layers`_).
7. **Aggregation and persistence** — rank by ``E_ads``; CSV / XYZ /
   metadata; optional VASP bundles when ``write_vasp_inputs=True``.

Campaign routing:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - API
     - ``molecules``
     - Path
   * - ``run_adsorption`` / ``_bo``
     - CSV or list
     - ``campaigns._run_binding_campaign``
   * - ``run_saturation`` / ``_bo``
     - CSV or list
     - ``workflow.run_saturation_screening`` (``bo_enabled`` from mode)

Both share ``process_molecule`` or ``process_molecule_bayesian`` (returning
``MoleculeScreenOutcome``) where applicable.


Module layout
-------------

::

   metalsurfer/
   ├── campaigns.py          # run_adsorption, run_adsorption_bo, run_campaign, ...
   ├── campaign_schema.py    # YAML schema for load_campaign_yaml / run_campaign
   ├── config.py             # AdsorptionConfig + nested BOConfig / BOTransferConfig
   ├── conformers.py         # SMILES → conformers
   ├── filters.py            # decomposition / desorption / duplicate filtering
   ├── io_results.py         # CSV, XYZ, optional VASP I/O, metadata
   ├── result_paths.py       # canonical results_{surface_type}/ path helpers
   ├── reporting.py          # typed FailureSummary formatting helpers
   ├── models.py             # typed result dataclasses
   ├── site_plugin_ids.py    # site_generator name ↔ material_type matrix
   ├── optimization/         # MLIP setup, batched relaxation (TorchSim / FairChem)
   ├── surface_prep/         # Substrate, prepare_substrate, freeze, …
   ├── symmetry.py           # spglib-based symmetry analysis
   ├── ml/                   # features, schema 4.0, regression; bayesian/ package
   ├── placement/            # site_* + generators / pose/ / policy
   └── workflow/             # orchestration by run mode
       ├── core.py           # standard per-molecule screening
       ├── bayesian.py       # BO-guided per-molecule screening
       ├── saturation.py     # sequential / multi-mol saturation
       ├── joint_tuplet.py   # exact-n joint config screen + joint BO
       ├── composite.py      # pack / batch-relax joint n-adsorbate configs
       ├── placement_fill.py # one-shot oversample + optional diversity retry
       ├── reference.py      # reference energy preparation
       └── shared.py         # bootstrap, outcomes, validation, autotune

``ml/bayesian/`` holds ``surrogate``, ``acquisition``, and ``transfer``
(same import path: ``metalsurfer.ml.bayesian``). ``placement/``
internals: ``site_types``, ``site_coords``, ``site_voronoi``,
``site_topology``, ``site_classify``, ``site_enumeration``,
``site_rolling_probe``, ``site_plugins``, ``site_ligands``, ``site_context``,
``occupancy``, ``policy``, ``spec_height_policy``, ``orientation``, ``clash``,
``cutoffs``, ``pose/`` (``context``, ``build``, ``height``, ``checks``,
``recovery``, ``finalize``), ``dissociative``, ``geometry``, ``_material``;
public orchestration in ``generators.py``. Top-level exceptions live in
``exceptions.py``. Site APIs are imported from
``site_enumeration`` / ``site_coords`` (also re-exported from
``metalsurfer.placement``).


Site detection
--------------

Implementation: ``placement/site_*`` plus ``placement/site_plugins.py``
(entry point: ``get_unified_sites``). Plugin names live in
``site_plugin_ids.py``. Core engines are ``site_rolling_probe`` (exact
Connolly / SAS wall contacts), ``site_voronoi`` (3D periodic free-volume
voids for porous frameworks), and ``site_topology`` (optional 2D slab
Delaunay and nanoparticle hull mesh).

Which points get proposed depends on ``site_generator``
(``auto`` / ``rolling_probe`` / ``voronoi`` / ``topology``).
Shared prep (validated PBC, radii) and post-steps (exact support-cardinality
classification, catalog clustering, optional spglib symmetry reduction,
deterministic sort) stay in the enumerator. Every plugin emits pre-anchored
candidates with validated outward normals and exact ``atom_indices`` (empty for
free-volume voids). Catalog ``Site.xyz`` is the unlifted anchor (support-plane
projection for wall sites, void centre for pores); the only adsorbate lift is
the contact solve in pose.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - ``site_generator``
     - Materials
     - Behaviour
   * - ``auto`` (default)
     - all
     - ``slab`` / ``nanoparticle`` → ``rolling_probe``;
       ``porous`` → ``rolling_probe`` (walls) + ``voronoi`` (free-volume voids
       when ``site_include_voids=True``)
   * - ``rolling_probe``
     - all
     - Exact rolling-probe (Connolly / SAS) wall contacts: probe sphere of
       radius ``site_probe_radius`` outside per-element covalent radii
       (``R_i = r_i + site_probe_radius``), tangent to 1 (atop), 2 (bridge), or
       3+ (hollow) framework atoms, with support-shell completion within
       ``site_contact_tolerance``, non-support sightline occlusion filtering,
       and unified outward ray exposure. Covers flat/stepped/oxide slabs,
       nanoparticles (including dents and 2D flakes), and porous pore walls.
   * - ``voronoi``
     - porous
     - 3D periodic Voronoi free-volume pore centres with per-element clearance
       ``>= site_void_min_clearance`` (capped at ``binding_distance_threshold``
       so detached mesopore centres do not fail desorption checks) and automatic
       long-channel ridge subdivision. Emits ``pore`` / ``void`` sites only.
   * - ``topology``
     - slab, nanoparticle
     - Fast crystal / convex-hull mesh generator: 2D Delaunay atop / bridge /
       3- and 4-fold hollow motifs on flat slabs (respecting ``side_policy`` and
       ``top_layer_tolerance``) and convex-hull + NN motifs on nanoparticles,
       filtered by probe clearance ``>= site_probe_radius``.

Generation follows the slab normal (``a × b``) and the surface plane — not
Cartesian ``z``.

Pipeline:

1. Resolve generator tuple from ``site_generator`` + ``material_type`` +
   ``site_include_voids``.
2. Run each plugin's ``generate`` → ``SiteCandidateBatch`` with pre-anchored
   ``vertices``, exact ``atom_indices``, outward ``normals``, and
   radius-subtracted ``clearances``.
3. Exact support-cardinality classification in ``build_site_records``:
   ``0 → pore (void)``, ``1 → atop (wall)``, ``2 → bridge (wall)``,
   ``≥3 → hollow (wall, hollow_order = len(support))``.
4. ``Site`` records: ``xyz``, local ``normal``, ``kind`` (``wall`` /
   ``void``), ``site_type``, ``slab_indices``, ``hollow_order``,
   ``env_fingerprint``, ``site_source``, ``material_type``. Placement switches
   on ``kind``; ``site_type`` stays for stratified sampling and CSV provenance.
5. Uniqueness in layers: (1) hemisphere-aware near-coincident thinning inside
   plugins; (2) catalog clustering with ``site_equivalence_tolerance`` — sites
   merge when close **and** they share the same ``env_fingerprint`` (support
   symbols + distance bins + side label; **not** ``site_source`` or classified
   ``site_type``) with non-opposing normals; clustering uses Cartesian MIC for
   the material PBC mask; (3) optional spglib symmetry reduction on the
   clustered list for molecular sampling on a clean substrate. Periodic matches
   use Cartesian MIC; cluster mode does not fold site–site deltas.
6. Final list sorted by fractional coordinates for deterministic
   ``site_index``. Sampling rank prefers voids, then hollow / bridge / atop,
   then larger clearance; a capped list reserves room for wall sites when
   both kinds exist.

``_get_unique_sites_for_specs`` returns a ``SiteContext`` with the sampling
catalog (``sites``), the full clustered list (``clustered_sites``), and the
resolved plugin name. A small bounded cache (keyed by geometry fingerprint +
site settings) backs ``resolve_site_context_for_sampling``, which:

1. Reuses unique-sites context when present, then applies symmetry.
2. Uses the full clustered list if substrate symmetry is broken
   (reconstruction or ionic motion). Adsorbates are stripped before that
   check, so they do not latch ``symmetry_broken``.
3. Otherwise tries spglib symmetry reduction on the clustered list (different
   ``site_type`` values stay separate); falls back to the clustered set on
   failure/empty.

Once the full slab has an adsorbate suffix, or when
``saturation_molecules_per_step`` > 1, sampling expands to the full clustered
list even if the substrate space group is unchanged. Occupancy then drops
vertices within ``min_adsorbate_separation`` of existing adsorbate atoms (using
bounded-column in-plane MIC distance that tapers continuously to 3D Euclidean
distance across pore cavities for wall sites, and 3D Euclidean MIC distance for
void sites). Multi-molecule steps reuse the per-geometry site cache. BO
features are geometry, not ``site_index``.

``SiteContext.sites`` is what molecular sampling draws from (clustered, then
optionally symmetry-reduced on a **clean** substrate; full clustered list under
coverage). ``clustered_sites`` is always the geometric clustering result used
by dissociative pairs and adatom hollow selection. Generators / pose that omit
an explicit context call ``site_context_for_sampling``, which resolves the same
path as production screening. Site uniqueness is ``site_equivalence_tolerance``
only.

Material strategies:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Type
     - Site strategy
   * - slab
     - Default ``auto`` runs ``rolling_probe``: exact 1/2/3/4+-atom wall
       contacts on flat, stepped, alloy, and oxide surfaces, respecting
       ``side_policy`` (``positive`` / ``negative`` / ``all``).
       Optional ``topology`` builds a fast 2D Delaunay mesh on the
       ``top_layer_tolerance`` band.
   * - nanoparticle
     - Default ``auto`` runs ``rolling_probe``: exact exterior 1/2/3/4+-atom
       contacts across regular polyhedra, cuboctahedral ``(100)`` facets,
       vacancy dents, and both faces of 2D flakes. Optional ``topology`` uses
       convex-hull + covalent-radius NN motifs. Cluster symmetry wraps
       transformed fractional coordinates in the padded box without folding
       site–site deltas.
   * - porous
     - Default ``auto`` composes ``rolling_probe`` (every internal pore wall)
       with ``voronoi`` (3D periodic free-volume pore centres with clearance
       ``>= site_void_min_clearance`` when ``site_include_voids=True``).

Key knobs: ``site_generator`` (``auto`` / ``rolling_probe`` / ``voronoi`` /
``topology``), ``site_probe_radius``, ``site_contact_tolerance``,
``site_include_voids``, ``site_void_min_clearance``, ``side_policy``,
``top_layer_tolerance``, ``site_equivalence_tolerance``,
``symmetry_tolerance``, ``n_jobs``.

.. list-table:: Which site-generator knobs apply where
   :header-rows: 1
   :widths: 36 64

   * - Knob group
     - Applies to
   * - ``site_probe_radius``
     - ``rolling_probe`` (expanded sphere radius), ``topology`` (probe
       clearance filter), and ``auto`` (including the porous auto-void lower
       floor when ``site_void_min_clearance=None``)
   * - ``site_contact_tolerance``
     - ``rolling_probe`` (and ``auto`` on all materials)
   * - ``site_include_voids``
     - ``auto`` on ``porous`` only (toggle 3D Voronoi voids alongside walls)
   * - ``site_void_min_clearance``
     - ``voronoi`` (and ``auto`` on ``porous`` when ``site_include_voids=True``)
   * - ``side_policy``
     - 2D ``slab`` only (``positive`` / ``negative`` / ``all``; ignored on
       nanoparticles and porous frameworks)
   * - ``top_layer_tolerance``
     - Optional ``topology`` slab plugin (and prep-time ``relax_top_layer``
       freeze band)
   * - ``n_jobs``
     - ``rolling_probe`` per-atom contact enumeration
   * - ``site_equivalence_tolerance``, ``symmetry_tolerance``
     - Shared clustering and symmetry post-process after every plugin

Plugin selection guidelines:

- Keep ``site_generator="auto"`` for production across slabs, nanoparticles,
  and porous frameworks.
- Tune ``site_probe_radius`` (default ``1.0`` Å) to probe tighter or wider
  wall pockets, ``site_void_min_clearance`` (default ``None``, auto-adapted
  to adsorbate size with a ``1.5`` Å standalone baseline) to control
  minimum porous channel/cage size, or ``site_include_voids=False`` for
  porous wall-only screening.
- Use ``site_generator="topology"`` when you specifically want the fast flat
  Delaunay / convex-hull mesh on ideal crystals or clusters.

Catalog ``Site.xyz`` is always the unlifted support-plane or void-centre
anchor. Support-plane anchors, placement heights, normals, environment
distances, and dissociative fragment pairs all use the same Cartesian minimum
image. Pore void vertices stay at the void centre; ``surface_ref`` is always
the local site frame (max support height along ``site.normal``; voids use
the void vertex).


Placement
---------

Surface reference under coverage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``_build_surface_reference_slab`` prefers a **prefix** whose length is the
site-base reference (saturation ``base_slab_for_sites`` /
``base_slab_for_sites_n``, or ``base_slab_for_frozen`` when that object still
plays the dual site+freeze role). Saturation appends adsorbates as a suffix
beyond the permanent covered slab; atoms between the site-base cut and the
permanent length are occupancy. Site enumeration and substrate distance
checks use the site-base view; the full slab is relaxed. Freeze defaults to
``FixAtoms`` on the prepared covered substrate and is independent of the site
cut.

Occupancy pruning
~~~~~~~~~~~~~~~~~
Occupancy masking (``_sites_clearance_and_anchor_mask`` in
``placement/occupancy.py``) filters the sampling ``SiteContext.sites`` catalog
(shortest **in-plane** MIC distance from each catalog anchor to existing
adsorbate atoms ≥ ``min_adsorbate_separation``, using each site's normal)
without remapping indices—replay/BO keep stable ``site_index`` values.
Under coverage that catalog is the full clustered list (symmetry reduction
is dropped), so unoccupied equivalent copies remain sampleable while
occupied columns are excluded. Atoms more than 2 Å behind the site normal
(``mic·n > 2`` for ``mic = site - existing``) are ignored, so a ligand on the
far side of a nanoparticle does not occupy the opposite face; atoms that sit
only slightly behind the tangent plane still count. When
``occupancy_use_footprint`` is enabled, survivors are ranked by kind,
coordination, and clearance (incoming disk
scaled by ``occupancy_footprint_scale``) rather than pruned by a second reject
mask; voids and higher-coordination sites come first when clearances tie
(sampling policy, not a separate uniqueness pass). Dissociative pairing reads
``SiteContext.clustered_sites`` (wall hollow/bridge subset) and shares occupancy
helpers in ``placement/occupancy.py``. Empty available sites yield no specs (no
random-XY fallback). Multi-molecule saturation weights species budgets by conformer count in
``distribute_placement_budget`` (species are only skipped when
``num_placements < len(active_molecules)``).

Enumeration / materialization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``policy.py`` — Cartesian product over conformers × sites × orientation
  knobs; **stratified** subsample to ``n_desired`` (seeded). On a bare
  surface the buckets are ``site_type``, and pores are preferred. Under
  coverage the bucket is how many occupied sites of the same type lie at
  neighbor-graph distance 1 or 2. Those counts are drawn equally, and
  ``site_type`` still rotates inside a count. A covered short draw keeps one
  upright contact pose on the clearest open site of each type, including a
  clearance tie, then fills the remaining slots by occupancy count.
  Draws cycle wall height shells (contact, halfway, van der Waals). Inside a
  shell the next sample is the next site type, then the next spanned site,
  then the next azimuth; conformer is last. Sites are ranked by ``kind``,
  coordination, and clearance, then spanned so each band opens on the closest
  non-overlapping clearance and the farthest one. Soft-prior draws prefer
  earlier indices (voids first when present). Under coverage the clearance is
  that molecule's footprint disk; the shared ``SiteContext.sites`` catalog is
  not rewritten. Normal, sequential, and n-tuple screens use that same open
  catalog and stratified order. Joint packs then choose each later member by
  the same occupancy-count round-robin against sites already in the group. A
  ratio at or below ``connectivity_multiplier`` is a hard clash.
- ``orientation.py`` — aromatic heuristics plus ``orient_from_spec`` used by
  pose. EN-down binder candidates are the electronegative elements (O, N, S,
  halogens) union formally charged atoms (``[CH2+]``, ``[C-]``), **unless**
  the SMILES carries ``[atom:map]`` tags (``[C:1]``, ``[N:2]``, …): tags are
  then the *exclusive* binder set so sampling can focus on experimentally
  known contact points (policy round-robins those tagged binders on the
  EN-down axis). RDKit heavy-atom order addresses conformer indices
  directly. Dissociative two-site
  placement uses ``_place_dissociative_two_sites_with_reason``
  / ``_generate_dissociative_placement_from_spec`` in ``dissociative.py``.
  Molecular / adatom placement goes through
  ``_pose_from_spec`` + validation/descriptor build in ``placement/pose/``.
- ``generators.py`` — public orchestration (enumerate, materialize, replay,
  complexity/budget). Optional ``placement_filter``;
  ``adaptive_parallel_fraction`` (default on).
  ``generate_placements_from_specs`` materializes a list of specs (optionally
  threaded); ``resolve_materialize_workers`` (in ``placement._parallel``,
  re-exported from ``generators``) maps joblib-style ``n_jobs`` /
  ``placement_materialize_workers`` to a concrete thread-pool size.
  ``rolling_probe`` site discovery, placement materialization, and BO surrogate
  fits inherit the same ``DEFAULT_N_JOBS`` (``-2``) when callers omit
  ``n_jobs``; workflow stages forward ``AdsorptionConfig.n_jobs``.
- After orientation, a **feasible height interval** along the site normal is
  solved once per rigid pose family (cached on the per-screen pose batch).
  Wall and dissociative poses use one interval: ``z_fraction`` 0.5 is the
  covalent contact, 0.7 is halfway, and 0.9 is the van der Waals standoff
  (``vdw_overlap_scale`` times the summed van der Waals radii, at least
  0.8 Å above the contact). Values below 0.5 still repeat the contact on
  walls and are dropped. Void sites stay on the free-volume centre; their
  half-width makes a 0.2 ``z_fraction`` step the same distance as the wall
  step from 0.5 to 0.7. When a ligand suffix is present, pair clearance
  includes those atoms. Empty intervals fail as ``infeasible_pose``;
  failed multi-contact at nominal on wall sites defers to recovery only when
  ``placement_distance_recovery=True`` and lateral XY recovery range is
  non-zero (otherwise fails immediately as ``insufficient_contact_atoms``).
  ``surface_ref`` is always local (support plane or void vertex).
- **Distance recovery** (default on): residual ``too_close`` / ``too_far`` /
  ``contact_distance_too_large`` / ``insufficient_contact_atoms`` /
  ``vdw_overlap`` try one analytic height nudge clamped into the feasible
  window when the worst penetration is along
  the normal; mostly in-plane clashes skip height; huge normal penetration
  fails before Packmol. Then chemistry-scaled clash descent when
  ``placement_clash_descent`` is on (discrete XY only when clash is off).
  On flat slabs (where the site normal aligns with the slab normal), in-plane
  offsets wrap periodic fractional coordinates cleanly; tilted slab sites and
  3D-PBC porous frameworks stay unwrapped to preserve normal projections.
  ``site_xy_frac_a/b`` record wrapped crystal fractions of the COM, including
  a dissociative centroid. ``adsorbate_overlap`` skips height. Overhead
  obstacles (``n_dot > 0``) reverse the height nudge across all material types
  (skipping height nudging when already at ``com_lo``). Void sites
  (``kind == "void"``) invert the height nudge toward the free-volume centre —
  not ``material_type``.
- **Dissociative** (``dissociative.py`` / ``_place_dissociative_two_sites_with_reason``):
  homonuclear diatomics when ``enable_dissociative_placement=True``. Keep
  ``skip_topology_check=True`` to disable post-relax connectivity checks for
  fragments. Pairs wall hollows and bridges on any material using the
  structure PBC mask; void sites are never dissociation anchors. Under
  periodic boundaries, fragment 2 is placed on the Cartesian minimum image
  of site ``j`` relative to site ``i``. Full-3D periodic pairs gate on that
  image length; slabs gate on the in-plane part of the same vector.
  Fragments share one lift direction (averaged site normals) so pair spacing
  is preserved; each site keeps a local support-plane height.
  Descriptor COM + identity quaternion feed ML;
  ``fragment_positions`` are replay-only.
- ``_materialize_spec_placements`` — failures become
  ``PlacementFailureEvent`` (BO negatives when enabled).

Placement fill
~~~~~~~~~~~~~~
One-shot fill clamps the target and request count to enumerable spec
``capacity`` only when ``placement_fill_clamp_to_capacity=True`` (default,
enumerating ``min(capacity, effective_target * placement_retry_oversample_max)``
specs; when ``False``, requesting ``effective_target *
placement_retry_oversample_max`` without capacity clamping), materializes them
in chunks of about ``effective_target`` (threaded via
``placement_materialize_workers``), and stops early once the target is met.
Family / overlap bans apply to the rest of the current pool between chunks.
When ``placement_retry_enabled``, the first pass is short, and either at least
one spec failed materialization, contact-family bans were recorded, or the
initial pool was undersized (``0 < len(pool) < effective_target``), one
diversity round re-enumerates
excluding those exact failed-spec keys plus reason-aware bans:
``adsorbate_overlap`` bans same-height ``z_fraction`` siblings immediately
and bans ``(conformer_index, site_index)`` after 3 repeated overlaps;
``too_close`` / ``vdw_overlap`` ban same-height ``z_fraction`` siblings;
``insufficient_contact_*`` / ``infeasible_pose`` exclude the orientation/tilt
family. Height is clipped into the feasible interval (not redrawn). BO eval
batches wrap pre-materialized cache hits (no generation backfill); the
geometry-valid pool is built once when features are extracted.

Initial geometry validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Always: covalent floor
``max(min_initial_distance, covalent_sum * min_contact_ratio)``. A pair is
too close when ``d <=`` that floor. Optional ``max_initial_distance``, then
optional van der Waals overlap when ``reject_vdw_overlaps``.
Under coverage: adsorbate–adsorbate disconnection via
``connectivity_multiplier`` (bonded when ``d <= m * (r_i + r_j)``).
Contact quality only when ``strict_initial_placement`` or
``require_multiple_contact``: closest approach, then at least
``min_contact_atoms`` atoms with
``d <= contact_covalent_scale * (r_i + r_j)`` (default scale 1.35), then
variance. User-facing summary: :doc:`configuration`.

Under saturation, substrate contact uses ``exclude_slab_atoms``;
pre-adsorbed atoms are checked with ``connectivity_multiplier`` covalent
thresholds.
Typed failure reasons include ``too_close``, ``too_far``, ``vdw_overlap``,
``adsorbate_overlap``, …


Placement materialization and ML injectivity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The surrogate sees **resolved absolute geometry**, not discrete site IDs.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Stage
     - Role
   * - ``PlacementSpec``
     - Enumeration template
   * - ``generate_placement_from_spec``
     - → ``PlacementDescriptor`` + ``Atoms``
   * - ``PlacementDescriptor`` / ``PlacementPose``
     - ``x_abs``, ``y_abs``, ``z_abs``, quat, …
   * - ``extract_descriptor_features``
     - **8 features:** x, y, z, ``conformer_index``, quat_w/x/y/z
       (``x``/``y``/``z`` ← ``x_abs``/``y_abs``/``z_abs``). These are the
       initial-pose geometry ingredients.

**Not in the feature vector:** ``site_index``, ``site_type``,
``hollow_order``, ``orientation_type``, tilts/azimuths, ``z_fraction``,
``face_flip``, ``fragment_positions``. CSV lean exports omit these; rich
mode writes them as ``initial_*`` provenance columns only.

BO candidates use ``build_spec_features_geometry_aware`` (materialize →
descriptor → ``extract_descriptor_features``), and
``generate_placement_from_pose`` replays a :class:`~metalsurfer.models.PlacementPose`.

Determinism: fractional site ordering, order-independent site dedup/clustering,
geometry-keyed site caches, seeded stratified subsample. Within a fixed
code version + slab, ``site_index → xyz`` is stable.


TorchSim batched relaxation
---------------------------

Many slab+adsorbate relaxations run **in parallel** on GPU
(``optimization/``). ``dispersion="d3"`` adds TorchSim DFT-D3(BJ) through
``SumModel`` for base ``omat`` (PBE) or ``uma-s-1p2p1-ft-r2scan``. The
default is off; ``oc25`` rejects a second dispersion term.

On CUDA, ``optimize_adsorbate_slab_batched``, ``optimize_isolated_molecules_batched``,
and ``relax_structures_batched`` all delegate to TorchSim 0.8+'s native
``ts.optimize()`` (chunked ``BinningAutoBatcher`` initialization feeding an
``InFlightAutoBatcher`` hot-swap loop), while ``batch_static`` uses
``ts.static(..., autobatcher=BinningAutoBatcher)``. On CPU (or single-system
batches), ``autobatcher=False`` runs directly while retiring converged systems
early.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Mechanism
     - Role
   * - ``ts.optimize`` + ``InFlightAutoBatcher``
     - Chunked init + inflight wave packing with early non-finite eviction
   * - ``estimate_parallel_relaxation_capacity``
     - One GPU memory probe; returns parallel width plus ``max_memory_scaler``
   * - ``(model_id, device, padding, mode, ...)`` scaler cache
     - Reused automatically across BO rounds and growing saturation slabs
   * - ``resolve_workload_config`` / ``resolve_workload_from_geometry``
     - Autotune ``num_placements`` / BO batches and persist the probed scaler
   * - ``relaxation_steps``
     - Total FIRE/LBFGS/BFGS step budget (default FIRE)

Leaving ``num_placements`` (and BO batch fields) as ``None`` is intentional:
the library sizes parallel work to GPU memory and fills
``autobatcher_max_memory_scaler`` from that probe so later BO batches and
saturation steps skip TorchSim re-estimation. Larger adsorbed systems pack
fewer inflight relaxations against the same scaler. Large explicit
``num_placements`` values are safe on small GPUs because only the active
inflight batch holds CUDA geometry tensors.

**Calculator / PBC:** ``material_type`` is required on the substrate and must
match the ASE PBC (slab ``[T,T,F]``, porous ``[T,T,T]``, nanoparticle
``[F,F,F]``). Site enumeration and placement read that validated
``atoms.get_pbc()`` mask (2D ignores one face; 3D does not). A mismatch
raises — flags are never rewritten. At the UMA boundary, copies may be
normalized to full periodic via ``calculator_pbc_for_atoms``; slabs enforce
perpendicular *c* ≥ 18 Å (``MIN_CALCULATOR_CELL_C_ANG``). Stored ``ScreeningResult.atoms``
restore material PBC via ``material_aware_pbc`` after the calculator
boundary. Post-relax desorption / decomposition / RMSD keep material-aware
PBC so calculator TTT cannot invent vacuum wraps.

**Prep vs adsorption relaxation:** TorchSim-backed substrate relaxations
(``ionic_only`` on all materials, and 3D ``cell_only`` / ``full`` via
``CellFilter.unit``) and multi-variant ``deposit_adatoms`` relaxations run
through native ``ts.optimize()``; masked 2D cell relaxations, custom ASE
constraints, and plain ASE calculators fall back to ASE's ``UnitCellFilter`` /
optimizer loop. Adsorption freeze masks come from ASE ``FixAtoms``
on the substrate reference. Saturation freezes from the prepared covered
slab by default (or an explicit ``base_slab_for_frozen`` override) so
indices ≥ that permanent length may relax; the site-base cut is a separate
``process_kwargs`` knob. Size in-plane during prep
(``resize_substrate_for_molecule``).


Validation layers
-----------------

1. **Per-candidate** (``_evaluate_optimized_candidate``): finite energy,
   ``min_interatomic_distance``, adsorbate force cap
   (``max_force_convergence``), desorption (``binding_distance_threshold``;
   skippable), ``max_adsorption_energy``.
2. **Batch** (``filter_results``): decomposition vs reference SMILES
   (``skip_topology_check`` disables), desorption re-check, then dedup.
   Dedup unwraps the trailing adsorbate along a minimum-spanning-tree bonded
   MIC path, subtracts its centroid, and matches atoms of one element with no
   rotation. Monoatomic adsorbates compare per-element sorted nearest-substrate
   coordination distances so distinct sites remain separate. The same binding
   pose on another terrace site or periodic image collapses, and the lowest
   energy inside ``energy_dedup_threshold`` is kept.
3. **Saturation step** (``_filter_adsorbate_unit_count`` /
   ``_adsorbate_unit_count_ok`` and joint ``_joint_topology_check``): adsorbate
   pool must have expected connected-fragment count (disabled when
   ``saturation_discard_topology_rearrangements=False`` or
   ``skip_topology_check=True``). In joint n-tuplet mode,
   ``_joint_topology_check`` also runs per-unit ``check_decomposition``
   whenever ``skip_topology_check=False``.

``fmax`` is the optimizer stop; ``max_force_convergence`` is the post-relax
reject threshold—raise both when accepting softer convergence. Batched
TorchSim runs evaluate per-system free-atom (and optional cell) force
convergence against ``fmax``, log a warning when any finite system stops
unconverged, and record ``converged`` on ``atoms.info``, ``ScreeningResult``, and CSV
exports.

``PlacementFailureEvent`` records ``placement_id``, ``stage``, and
``reason``; aggregated in logs and optionally fed to BO as penalty labels
(``bo.include_failure_negatives``).


Bayesian screening and transfer
-------------------------------

Finite ``PlacementSpec`` pool → initial batch (``bo.initial_sampling``,
default ``spread_xyz``) → geometry-aware features → surrogate → acquisition
(LCB / EI / PI; default EI with ``bo.acquisition_xi=0.01``; EI/PI evaluate
continuously for all ``sigma > 0``, using the degenerate Dirac branch only at
exact ``sigma == 0`` and falling back to ``-mu`` only when every valid
candidate has ``sigma <= ACQUISITION_SIGMA_FLOOR``) until ``bo.total_batches``
acquisition rounds after the initial batch.

Surrogates (``bo.surrogate``): ``random_forest``, ``extra_trees``,
``gradient_boost`` (default), ``ridge``, ``gaussian_process``, ``ensemble``.
All surrogates wrap inputs in ``_PoseMetricScaler``, embedding unit quaternions
via the antipodal-invariant chordal map
:math:`\tfrac{1}{2}\operatorname{vec}(R(q))` (matching OOF-calibrated residual
1-NN uncertainty for ``gradient_boost`` / ``ridge`` and ``spread`` diversity);
tree/HGB surrogates also apply small-sample leaf clamping during early batches.
Transfer-capable models accept per-sample weights; ``gaussian_process`` does
not (omitting ``bo.transfer`` with ``surrogate="gaussian_process"``
auto-disables transfer; GP is omitted inside ``ensemble`` when transfer weights
are active, while OOF trust gating compares against the deployable unweighted
4-member baseline including GP). Decomposed or
topologically rearranged poses are treated as penalty observations inside the
BO loop so invalid structures cannot poison ``best_energy`` or ``BOStepMemory``.

Eval budget once autotuned:
``bo.initial_random + bo.total_batches * bo.batch_size``.

Nested config: :class:`~metalsurfer.BOConfig` on ``AdsorptionConfig.bo``
(with ``bo.transfer`` = :class:`~metalsurfer.BOTransferConfig`). Flat
``bo_*`` / ``bo_transfer_*`` constructor and YAML keys are rejected.

Saturation transfer
~~~~~~~~~~~~~~~~~~~
Each step returns a ``BOStepMemory`` and records ``BOTransferInfo`` on
``SaturationStepResult.transfer`` (multi-mol:
``transfer_by_molecule``). Next step receives prior memory via
``_bo_transfer_memory_in``:

- ``weighted`` (default) — windowed priors
  (``bo.transfer.prior_step_window``), recency / occupancy / similarity
  weights, ``bo.transfer.weight_cap``.
- ``cumulative_refit`` — merge all prior step memories.

Trust logic can auto-disable transfer when it hurts fit. Multi-molecule
saturation keeps **per-adsorbate** memory chains (no cross-species
sharing).


Run modes
---------

User-facing recipes: :doc:`configuration`. Internals:

- ``adsorption`` / ``adsorption_bo`` — enumerate or BO-guide over the discrete
  pool (geometry-aware features above).
- ``saturation`` / ``saturation_bo`` — screen → commit best ``Ω < 0`` →
  refresh → repeat. n-tuplet and competitive modes live in
  ``workflow/joint_tuplet.py`` / ``workflow/saturation.py``. Stop on empty
  commit, ``Ω ≥ 0``, no placements, or ``saturation_max_steps``.
- Compare structures to **post-adatom** substrate files when adatoms were
  deposited. ``symmetry_broken`` still fingerprints the substrate prefix
  (adsorbates stripped); once a suffix is present, sampling occupancy-prunes
  occupied vertices.


Typed data model
----------------

See :doc:`../api/models`. Field defaults: :doc:`../api/config`.


Output structure
----------------

Root: ``results_{surface_type}/`` (see :func:`~metalsurfer.results_dir_for`).

- ``adsorption_energies_detailed.csv`` / ``adsorption_energy_summary.csv`` —
  binding. Re-running with ``skip_existing=False`` (including zero-result
  reruns) prunes stale CSV rows for re-screened molecules via
  ``save_summary_results(..., prune_keys=...)`` while preserving untouched
  molecules.
- ``saturation_summary.csv`` / ``saturation_details.csv`` — saturation.
- ``saturation_placements_detailed.csv`` and ``step_{NNN}_placements/`` when
  ``saturation_save_all_placements=True`` (default); both single- and
  multi-molecule rows emit aligned ``bo_transfer_*`` columns, and
  multi-molecule folder/CSV labels (``saturation_molecule_label``) sort
  species canonically, escape ``~`` / ``_``, and hash-truncate with ``~h<16hex>``
  at 180 UTF-8 bytes (within ``validate_safe_path_label``'s 200-byte UTF-8
  path-label cap).
- ``xyz_structures/`` (including optional ``sites_plugin*.xyz`` /
  ``sites_final*.xyz`` when ``debug_write_sites=True`` — written as
  ``sites_plugin_{label}_stepNNN.xyz`` / ``sites_final_{label}_stepNNN.xyz``
  for saturation — and ``initial_*.xyz`` / ``stepNN_*initial_*.xyz`` when
  ``debug_write_initial_placements=True``), optional ``vasp_inputs/``,
  ``run_metadata.json``, and the ``.metalsurfer.lock`` POSIX ``flock`` sidecar
  (created in the results directory to serialize read-modify-write metadata/CSV
  merges and multi-file saturation-step XYZ updates across threads and
  processes, falling back to in-process locking on unsupported filesystems and
  listed in ``.gitignore``). Rewriting placement or saturation artifacts prunes
  superseded generated files (``conformer_*.xyz``,
  ``conformer_*_adsorbate.xyz``, saturation ``step_*`` XYZ /
  ``step_*_placements/``, and generated VASP ``POSCAR`` / ``INCAR`` /
  ``KPOINTS``) while preserving user/external DFT files (e.g. ``OUTCAR``,
  ``POTCAR``). Atomic writers ``fsync`` both the temporary file and its parent
  directory before/after ``os.replace``.
- ``run_metadata.json`` is serialized as strict RFC 8259 JSON
  (``allow_nan=False``; ``np.generic`` and ``os.PathLike`` are converted while
  non-JSON-serializable objects raise ``TypeError``) and records top-level
  ``timestamp``, ``surface_type``, as-authored ``config`` (callables omitted),
  ``placement_filter_set``, optional campaign keys (``campaign`` using the
  canonical campaign kind ``"adsorption"`` / ``"adsorption_bo"`` /
  ``"saturation"`` / ``"saturation_bo"``, ``molecules``, ``n_molecules``,
  ``n_saturation_runs`` on direct ``save_saturation_results`` writes,
  ``resolved_configs`` for per-run/molecule autotuned saturation configs), and
  ``input`` / ``results`` / ``timing`` blocks (``results.total_configurations``
  and ``n_configurations`` count post-filter surviving configurations).
  Repeated writes merge nested dicts recursively, whereas ``config`` uses
  atomic-replace/delete semantics (a non-``None`` value replaces wholesale;
  ``None`` deletes the key) and ``resolved_configs`` shallow-merges top-level
  molecule keys (replacing each updated molecule's config wholesale while
  preserving untouched molecules, leaving prior saturation ``resolved_configs``
  intact when a binding campaign shares the same directory, and deleting the
  key only when ``None`` is passed explicitly).

Writers and CSV row builders share path layout via :mod:`metalsurfer.result_paths`
(directory helpers such as ``molecule_all_xyz_dir`` / ``saturation_xyz_dir``,
plus leaf names such as ``conformer_xyz_name``, ``step_placements_dirname``,
and ``FINAL_SATURATED_SLAB_XYZ``). Result-object export helpers (``to_row``,
``to_rows``, ``format_completion``, …) live on the typed result classes so
scripts need not import internal I/O helpers.


Dataset logging and ML
----------------------

Feature schema: eight numeric columns — the initial-pose replay ingredients
(absolute COM ``x``/``y``/``z`` from ``x_abs``/``y_abs``/``z_abs``,
``conformer_index``, unit quaternion). Campaign CSV exports are **lean by
default** (features + energies/labels + ``context_hash``). Set
``export_placement_provenance=True`` to also write ``initial_*`` pre-relax
provenance (site, orientation, ``initial_fragment_positions``, …) and full
``ctx_*`` settings. Those provenance fields describe the placement that was
started, not the relaxed geometry (relaxed structures remain in XYZ/POSCAR;
``distance`` / energies are post-relax).

Utilities: ``extract_descriptor_features``, ``extract_features_from_dataset``,
and :class:`~metalsurfer.ml.schema.ComputationContext`. Schema versioning in
``ml/schema.py`` (``SCHEMA_VERSION`` **4.0**) is validated on
``extract_features_from_dataset`` when a ``schema_version`` column is present.
``PlacementPose`` rejects ``orientation_type="dissociative"`` at construction
time. Shared numerics live in ``_numeric_defaults.py``.


Comparison with AdsorbML and BOSS
---------------------------------

Shared goal: low-energy adsorbate–surface configurations and
:math:`E_\mathrm{ads}`.

**AdsorbML** (Ulyssi et al., npj Comput. Mater. 2023) — ML ranks; final
energy from DFT. Heuristic + random surface sampling; GPU relax-then-rank.
Metalsurfer uses an MLIP end-to-end, orientation-aware discrete placement,
TorchSim in-flight batching, and multi-step saturation with optional BO
transfer. Prefer AdsorbML-style hybrid when you need DFT-grade publication
energies (export Metalsurfer structures for external DFT).

**BOSS** (Todorović & Rinke; continuous GP-BO on building-block DoF) —
learns a continuous PES with few expensive evaluations. Metalsurfer
enumerates a discrete ``PlacementSpec`` pool and relaxes atomistically with
batched MLIP—BOSS-inspired in spirit, not a drop-in replacement. Prefer BOSS
for bulky adsorbates with few effective DoF under a DFT budget.

Prefer Metalsurfer for high-throughput screening, MOFs/nanoparticles, and
many-step coverage on generalizable MLIPs (``run_saturation_bo``).


Design heuristics
-----------------

- Many placements, not one pose: binding energy is the best of a filtered
  sample.
- Saturation stops when a step commits nothing, when the next adsorption is
  unbound (``Ω ≥ 0``, or ``Ω_tuplet ≥ 0`` for multi-winner steps), or at
  ``saturation_max_steps`` — not at an explicit coverage fraction.
- Rigid substrate by default during adsorption (prep ``FixAtoms``);
  ``relax_top_layer=True`` is a material-aware shortcut distinct from the
  site-enumeration top-layer mask.
- Symmetry accelerates clean-slab site catalogs. After the first adsorbate,
  when n-tuplet co-adsorption will place more than one molecule, or once the
  substrate fingerprint vs the clean reference breaks, sampling uses the
  full clustered lattice and occupancy-prunes occupied sites.
- GPU-first TorchSim + optional BO transfer for deep coverage.
- Layered topology guards; prefer ``enable_dissociative_placement=True``
  with ``skip_topology_check=True`` for fragmented H₂-like adsorbates.
- Substrate-only site view + occupancy prune under coverage.
- Geometry-only ML features: site indices label enumeration slots; the
  surrogate sees materialized absolute poses.


Dependencies
------------

Core: ``numpy``, ``ase``, ``pandas``, ``rdkit``, ``scipy``,
``scikit-learn``, ``spglib``. Optional MLIP: ``torch``,
``torch-sim-atomistic``, FairChem/UMA. Missing optional deps raise
``DependencyMissingError``. Python **3.12+**.
