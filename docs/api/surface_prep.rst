Substrate preparation
=====================

.. py:module:: metalsurfer.surface_prep

All substrate and material preparation lives in ``metalsurfer.surface_prep``
(with freeze helpers re-exported from ``metalsurfer.surface_prep.freeze``).
Campaign APIs validate substrates but never align, resize, rewrite constraints,
or re-equilibrate ionic positions.

For layout conventions, prep equilibration vs adsorption freeze policies,
relaxation modes/knobs, and step-by-step recipes, see
:doc:`../guides/surface_engineering`.

Orchestration reference
-----------------------

.. autofunction:: metalsurfer.surface_prep.prepare_substrate

.. autofunction:: metalsurfer.surface_prep.finalize_substrate

.. autofunction:: metalsurfer.surface_prep.relax_substrate

.. autofunction:: metalsurfer.surface_prep.resize_substrate_for_molecule

.. note::

   :func:`~metalsurfer.surface_prep.prepare_substrate` writes a single
   finalized reference file under ``results_dir`` (no stale intermediates):
   ``clean_slab.xyz`` (bulk only), ``clean_{host}_{guest}_{pct}_slab.xyz``
   (alloy), ``clean_slab_{symbol}{pct}.xyz`` (adatoms, e.g.
   ``clean_slab_Au20.xyz``), or
   ``clean_{host}_{guest}_{pct}_slab_{symbol}{pct}.xyz`` when alloy and
   adatoms are combined (loaded ``slab`` / ``slab_file`` inputs without alloy
   or adatoms write no file). Pass ``results_dir=None`` when chaining
   building-block helpers directly. Saturation freezes from the post-prep
   substrate ``FixAtoms`` by default; when that substrate includes a permanent
   pre-adsorbed suffix, pass ``base_slab_for_sites_n`` or
   ``base_slab_for_sites`` via ``process_kwargs`` so site/occupancy logic
   excludes that suffix while freeze remains on the full prepared substrate.

Building-block reference
------------------------

.. autofunction:: metalsurfer.surface_prep.ensure_slab_z_alignment

.. autofunction:: metalsurfer.surface_prep.apply_surface_constraints

.. autofunction:: metalsurfer.surface_prep.validate_substrate

.. autofunction:: metalsurfer.surface_prep.validate_substrate_conformer_sizing

.. autofunction:: metalsurfer.surface_prep.create_slab_from_bulk

.. autofunction:: metalsurfer.surface_prep.create_slab_from_atoms

.. autofunction:: metalsurfer.surface_prep.substitute_alloy

.. autofunction:: metalsurfer.surface_prep.deposit_adatoms

Freeze helpers
--------------

Compute and inspect the ASE ``FixAtoms`` constraints attached during prep;
campaign APIs read ``frozen_indices_from_constraints``.

.. autofunction:: metalsurfer.surface_prep.identify_relaxable_surface_indices

.. autofunction:: metalsurfer.surface_prep.compute_frozen_indices

.. autofunction:: metalsurfer.surface_prep.frozen_indices_from_constraints

.. autofunction:: metalsurfer.surface_prep.check_frozen_substrate_displacement

.. autofunction:: metalsurfer.surface_prep.log_substrate_freeze_policy

.. autoclass:: metalsurfer.surface_prep.Substrate
   :members:
   :undoc-members:
