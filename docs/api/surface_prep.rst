Substrate preparation
=====================

All substrate and material preparation lives in :mod:`metalsurfer.surface_prep`.
Import from this module — campaign APIs validate substrates but never align,
resize, rewrite constraints, or re-equilibrate ionic positions.

Freeze helpers live in :mod:`metalsurfer.surface_prep.freeze` (re-exported from
:mod:`metalsurfer.surface_prep`). Slab construction / alloy / adatom
implementation lives in :mod:`metalsurfer.surface_prep._surfaces`.

Layout conventions and worked examples: :doc:`../guides/surface_engineering`.

Two stages: prep equilibration vs adsorption freeze
---------------------------------------------------

Prep equilibration
~~~~~~~~~~~~~~~~~~

:func:`~metalsurfer.surface_prep.prepare_substrate`

By default, :func:`~metalsurfer.surface_prep.prepare_substrate` **relaxes substrate
ionic positions** via TorchSim ``ts.optimize()`` (falling back to ASE for plain
ASE calculators, custom non-``FixAtoms`` constraints, or 2D masked lateral cell
relaxations) with ``AdsorptionConfig.slab_relaxation_mode="ionic_only"``.
The substrate passed to ``run_adsorption`` / ``run_saturation`` should be this
**equilibrated reference** — ``E(slab)`` and ``E_ads`` are defined relative to it.
Hand-built clusters, slabs from bulk, and loaded ``Atoms`` are all relaxed unless
you set ``slab_relaxation_mode="none"`` (experimental geometries that must not move:
MOF CIF, paper DFT slabs, published graphene-oxide models, saturation snapshot XYZ).

Adsorption / saturation (campaign APIs)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

During placement optimization, **only the adsorbate and any substrate atoms not
listed in ASE ``FixAtoms`` can move**. Campaign entry points read
``frozen_indices_from_constraints`` on the prep substrate (or saturation
``base_slab``) and log which atoms are frozen vs free.

:func:`~metalsurfer.surface_prep.prepare_substrate` and
:func:`~metalsurfer.surface_prep.finalize_substrate` attach ``FixAtoms`` via
:func:`~metalsurfer.surface_prep.apply_surface_constraints` using prep-time
keyword arguments ``relax_top_layer``, ``freeze_symbols``, and
``top_layer_tolerance``.

+--------------------------------+-----------------------------------------------+
| Kwarg / value                  | Effect during placement relaxation            |
+================================+===============================================+
| ``relax_top_layer=False``      | All substrate atoms frozen (default, rigid    |
| (default)                      | reference surface)                            |
+--------------------------------+-----------------------------------------------+
| ``relax_top_layer=True``       | Material-aware shortcut: interior frozen;     |
|                                | exposed surface free (see table below)        |
+--------------------------------+-----------------------------------------------+
| ``freeze_symbols`` set         | Only listed elements frozen (set              |
|                                | ``relax_top_layer=False``; combining          |
|                                | non-empty ``freeze_symbols`` with             |
|                                | ``relax_top_layer=True`` raises               |
|                                | ``ValueError``)                               |
+--------------------------------+-----------------------------------------------+

When ``relax_top_layer=True``, which atoms stay free depends on the
``material_type`` keyword passed to ``prepare_substrate`` /
``finalize_substrate`` (stored on the returned
:class:`~metalsurfer.surface_prep.Substrate`).

+--------------------+---------------------------------------------------------+
| ``material_type``  | Free atoms (within ``top_layer_tolerance``)             |
+====================+=========================================================+
| ``"slab"``         | Height-clustered outermost dense substrate layer (after |
|                    | peeling sparse decorations and chemically disjoint      |
|                    | adsorbate overlayers) plus all atoms within             |
|                    | ``top_layer_tolerance`` of or above that layer. Not the |
|                    | stepped ``top_layer_mask_by_normal`` used for site      |
|                    | discovery.                                              |
+--------------------+---------------------------------------------------------+
| ``"nanoparticle"`` | Outermost shell (max distance from centre of mass)      |
+--------------------+---------------------------------------------------------+
| ``"porous"``       | Pore-wall atoms within ``top_layer_tolerance`` of each  |
|                    | pore site's nearest framework distance                  |
+--------------------+---------------------------------------------------------+

A ``top_layer_tolerance`` large enough to free every atom (e.g. thicker than the
slab) triggers a warning and freezes the entire substrate instead of attaching
empty ``FixAtoms``.

For custom freeze patterns, attach ASE ``FixAtoms`` yourself or call
``apply_surface_constraints`` / ``finalize_substrate`` with ``freeze_symbols``.

Deliberate no freeze
~~~~~~~~~~~~~~~~~~~~
Build or finalize geometry without calling
``apply_surface_constraints``, or clear constraints on the ``Atoms`` object
before ``run_*``. Campaign APIs warn when FixAtoms are absent but do **not**
auto-freeze — a fully mobile substrate remains intentional. Freeze policy is
prep-only (not on ``AdsorptionConfig`` / ``run_*``).

Example — rigid substrate (default) vs top-layer relaxation::

   config = AdsorptionConfig()

   # Default: prep equilibrates ions, then entire substrate is frozen during adsorption
   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       material_type="slab",
       config=config,
   )

   # Allow the top surface layer to relax with the adsorbate
   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       material_type="slab",
       config=config,
       relax_top_layer=True,
   )

   # Skip prep equilibration (experimental geometry only)
   config = AdsorptionConfig(slab_relaxation_mode="none")
   substrate = prepare_substrate(
       slab=mof_atoms,
       material_type="porous",
       config=config,
       align=False,
   )

Recommended import
------------------

.. code-block:: python

   from metalsurfer import AdsorptionConfig
   from metalsurfer.surface_prep import (
       prepare_substrate,
       resize_substrate_for_molecule,
   )

   config = AdsorptionConfig(seed=42)
   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       material_type="slab",
       config=config,
       results_dir="results_demo",
   )

Public API overview
-------------------

Orchestration
~~~~~~~~~~~~~

- :func:`~metalsurfer.surface_prep.prepare_substrate` — build/load/modify/finalize
- :func:`~metalsurfer.surface_prep.finalize_substrate` — PBC + ``FixAtoms`` + validate
  after custom step-by-step edits (does **not** relax)
- :func:`~metalsurfer.surface_prep.relax_substrate` — TorchSim / ASE equilibration of a
  reference substrate (building block and loaded-slab path inside ``prepare_substrate``)
- :func:`~metalsurfer.surface_prep.resize_substrate_for_molecule` — material-aware
  supercell expansion after conformer generation (2D in-plane for slabs, 3D for
  porous frameworks; nanoparticles validate box clearance without periodic
  cluster duplication)

Layout, PBC, constraints, validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- :func:`~metalsurfer.surface_prep.apply_material_pbc`
- :func:`~metalsurfer.surface_prep.ensure_slab_z_alignment`
- :func:`~metalsurfer.surface_prep.apply_surface_constraints`
- :func:`~metalsurfer.surface_prep.validate_substrate`
- :func:`~metalsurfer.surface_prep.accept_substrate_for_api`
- :func:`~metalsurfer.surface_prep.coerce_substrate`

``finalize_substrate`` runs full ``validate_substrate`` and marks the
:class:`~metalsurfer.surface_prep.Substrate` as ``finalized``.
``material_type`` is optional when the input is already a ``Substrate``
(it is read from the object) and required for bare ASE ``Atoms``. Campaign
bootstrap then uses ``accept_substrate_for_api``, which only re-checks API
invariants for finalized substrates (no second full vacuum/cell pass).
Conformer sizing stays in screening prep after resize.
``coerce_substrate(..., copy=False)`` returns an existing substrate
unchanged; pass ``copy=True`` when isolation is required.

Construction and modification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- :class:`~metalsurfer.surface_prep.Substrate`
- :func:`~metalsurfer.surface_prep.create_slab_from_bulk`
- :func:`~metalsurfer.surface_prep.create_slab_from_atoms`
- :func:`~metalsurfer.surface_prep.substitute_alloy`
- :func:`~metalsurfer.surface_prep.deposit_adatoms`

In-plane sizing
~~~~~~~~~~~~~~~

- :func:`~metalsurfer.surface_prep.auto_resize_substrate_for_molecule`
- :func:`~metalsurfer.surface_prep.compute_minimum_supercell`

Relaxation
----------

Prep-time relaxation equilibrates the **reference substrate** before campaign
APIs run. With a ``TorchSimCalculator``, :func:`~metalsurfer.surface_prep.relax_substrate`
and :func:`~metalsurfer.surface_prep.deposit_adatoms` delegate to native TorchSim
``ts.optimize()`` (relaxing all adatom candidate variants together in one GPU
batch and caching final energies via ``TorchSimCalculator.from_precomputed``),
falling back automatically to ASE for plain ASE calculators, custom
non-``FixAtoms`` constraints, or 2D slab masked cell relaxations
(``UnitCellFilter``). Prep equilibration knobs remain separate from placement
relaxation knobs (``fmax``, ``relaxation_steps``, ``ts_optimizer``
on :class:`~metalsurfer.AdsorptionConfig`).

:func:`~metalsurfer.surface_prep.prepare_substrate` accepts knobs named like
``AdsorptionConfig.slab_relaxation_*``. Explicit keyword arguments override
*config* for each stage.

Prep-time MLIP relaxation uses ``model_name`` and ``device`` from the
:class:`~metalsurfer.AdsorptionConfig` passed as *config* (or from a default
config built when *config* is omitted). Pass ``AdsorptionConfig(model_name=...,
device=...)`` rather than relying on undocumented kwargs.

Relaxation knob mapping:

+--------------------------------+-----------------------------------------------+
| ``prepare_substrate`` kw       | ``AdsorptionConfig`` field                    |
+================================+===============================================+
| ``slab_relaxation_mode``       | ``slab_relaxation_mode``                      |
+--------------------------------+-----------------------------------------------+
| ``slab_relaxation_optimizer``  | ``slab_relaxation_optimizer``                 |
+--------------------------------+-----------------------------------------------+
| ``slab_relaxation_fmax``       | ``slab_relaxation_fmax`` (falls back to       |
|                                | ``fmax`` when unset)                          |
+--------------------------------+-----------------------------------------------+
| ``slab_relaxation_steps``      | ``slab_relaxation_steps``                     |
+--------------------------------+-----------------------------------------------+
| ``adatom_relaxation_*``        | defaults to ``slab_relaxation_*`` on *config* |
|                                | when unset (``adatom_relaxation_fmax=None``   |
|                                | falls back to ``config.slab_relaxation_fmax`` |
|                                | and then ``config.fmax``)                     |
+--------------------------------+-----------------------------------------------+

The ``fmax <= max_force_convergence`` check on
:class:`~metalsurfer.AdsorptionConfig` applies only to placement ``fmax`` (not
prep ``slab_relaxation_fmax`` or ``adatom_relaxation_fmax``).

When each stage runs
~~~~~~~~~~~~~~~~~~~~

- **Bulk creation** (``bulk_id=...``): ``slab_relaxation_*`` is passed to
  :func:`~metalsurfer.surface_prep.create_slab_from_bulk` (clean slab, before
  alloy/adatom stages).
- **Loaded substrate** (``slab=...`` or ``slab_file=...``): ``slab_relaxation_*``
  runs via :func:`~metalsurfer.surface_prep.relax_substrate` on the **clean**
  loaded structure, before alloy/adatom stages and
  :func:`~metalsurfer.surface_prep.finalize_substrate`.
- **Adatom deposition**: ``adatom_relaxation_*`` is passed to
  :func:`~metalsurfer.surface_prep.deposit_adatoms`.

Modes
~~~~~

- ``"none"`` — no relaxation.
- ``"ionic_only"`` — relax atomic positions with fixed cell (default).
- ``"cell_only"`` — relax cell with ionic coordinates constrained (requires stress).
- ``"full"`` — relax both ionic coordinates and cell (requires stress).

Default UMA ``oc25`` does not expose stress; use ``"ionic_only"`` (or
``"none"``) unless you switch to a stress-capable model.

Example: equilibrate the clean slab, then relax after adatom deposition:

.. code-block:: python

   config = AdsorptionConfig(
       slab_relaxation_mode="ionic_only",
       slab_relaxation_steps=250,
   )
   substrate = prepare_substrate(
       bulk_id="mp-81",
       miller_indices=(1, 1, 1),
       adatom_symbol="Au",
       adatom_coverage=0.20,
       material_type="slab",
       config=config,
       adatom_relaxation_mode="ionic_only",
   )

Orchestration reference
-----------------------

.. autofunction:: metalsurfer.surface_prep.prepare_substrate

.. autofunction:: metalsurfer.surface_prep.finalize_substrate

.. autofunction:: metalsurfer.surface_prep.relax_substrate

.. autofunction:: metalsurfer.surface_prep.apply_material_pbc

.. autofunction:: metalsurfer.surface_prep.resize_substrate_for_molecule

Prep writes reference structures under ``results_dir`` (for example
``clean_slab.xyz`` before adatoms and ``clean_slab_Au20.xyz`` after 20\%
coverage). By default saturation freezes from the post-prep slab
(``FixAtoms`` on that structure). When the prepared substrate already includes
a permanent pre-adsorbed suffix, pass an explicit site-base cut via
``process_kwargs`` (``base_slab_for_sites_n`` or ``base_slab_for_sites``) so
site/occupancy logic does not treat that suffix as surface; freeze still
defaults to the full post-prep slab. Compare placement-relaxed geometries to
the file that matches the freeze reference, not an earlier prep snapshot.

Building-block reference
------------------------

.. autofunction:: metalsurfer.surface_prep.ensure_slab_z_alignment

.. autofunction:: metalsurfer.surface_prep.apply_surface_constraints

.. autofunction:: metalsurfer.surface_prep.validate_substrate

.. autofunction:: metalsurfer.surface_prep.validate_substrate_conformer_sizing

.. autofunction:: metalsurfer.surface_prep.accept_substrate_for_api

.. autofunction:: metalsurfer.surface_prep.create_slab_from_bulk

.. autofunction:: metalsurfer.surface_prep.create_slab_from_atoms

.. autofunction:: metalsurfer.surface_prep.substitute_alloy

.. autofunction:: metalsurfer.surface_prep.deposit_adatoms

.. autofunction:: metalsurfer.surface_prep.coerce_substrate

.. autofunction:: metalsurfer.surface_prep.compute_minimum_supercell

.. autofunction:: metalsurfer.surface_prep.auto_resize_substrate_for_molecule

Freeze helpers
--------------

Live in :mod:`metalsurfer.surface_prep.freeze` (re-exported from
:mod:`metalsurfer.surface_prep`). These compute and inspect the ASE ``FixAtoms``
attached during prep; campaign APIs read ``frozen_indices_from_constraints``.

.. autofunction:: metalsurfer.surface_prep.identify_relaxable_surface_indices

.. autofunction:: metalsurfer.surface_prep.top_layer_indices_by_height

.. autofunction:: metalsurfer.surface_prep.compute_frozen_indices

.. autofunction:: metalsurfer.surface_prep.frozen_indices_from_constraints

.. autofunction:: metalsurfer.surface_prep.max_frozen_substrate_displacement

.. autofunction:: metalsurfer.surface_prep.check_frozen_substrate_displacement

.. autofunction:: metalsurfer.surface_prep.log_substrate_freeze_policy

.. autofunction:: metalsurfer.surface_prep.format_atom_index_ranges

.. autoclass:: metalsurfer.surface_prep.Substrate
   :members:
   :undoc-members:
