Surface Engineering
===================

Substrates can be prepared programmatically before any campaign. When both
modifications are requested, alloy substitution runs before adatom deposition.


Slab Geometry
-------------

For ``material_type="slab"``, Metalsurfer uses a bottom-anchored layout:

- substrate atoms start at ``min(z) ≈ 0``
- the adsorption surface sits at ``max(z)``
- vacuum lies only in +z above the surface

:func:`~metalsurfer.surface_prep.create_slab_from_bulk`,
:func:`~metalsurfer.surface_prep.create_slab_from_atoms`, and
:func:`~metalsurfer.surface_prep.prepare_substrate` apply z-alignment during
**prep** (not inside ``run_*``):
:func:`~metalsurfer.surface_prep.ensure_slab_z_alignment` unwraps slabs
straddling the periodic ``c``-face before bottom-anchoring, and frozen-atom
displacement checks use minimum-image displacements under PBC.


Campaign-ready substrates
-------------------------

Prepare every substrate with :func:`~metalsurfer.surface_prep.prepare_substrate`
(or lower-level helpers in ``metalsurfer.surface_prep``; see
:doc:`../api/surface_prep`). Prep equilibrates ions, sets PBC, attaches
``FixAtoms``, and validates; campaign APIs re-validate without re-relaxing or
re-freezing.

A prepared :class:`~metalsurfer.surface_prep.Substrate` provides:

- Required ``material_type`` (``"slab"``, ``"nanoparticle"``, or ``"porous"``)
  matching ASE PBC (``[T,T,F]``, ``[F,F,F]``, or ``[T,T,T]``)
- Equilibrated ions (default ``slab_relaxation_mode="ionic_only"``), or
  ``"none"`` to preserve published coordinates
- Bottom-anchored layout (``min(z) ≈ 0``) for slabs
- ASE ``FixAtoms`` (default: entire substrate frozen; ``relax_top_layer=True``
  frees a surface band)
- Adequate periodic cell size for the adsorbate (see
  :func:`~metalsurfer.surface_prep.resize_substrate_for_molecule`)


One-Call Preparation
--------------------

:func:`~metalsurfer.surface_prep.prepare_substrate` combines slab construction,
alloy substitution, adatom deposition, relaxation, and finalization:

.. code-block:: python

   from metalsurfer import AdsorptionConfig
   from metalsurfer.surface_prep import prepare_substrate

   config = AdsorptionConfig(seed=42)

   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       supercell=(2, 2, 1),
       alloy_guest="Cu",
       alloy_fraction=0.25,
       enforce_top_layer_fraction=True,
       adatom_symbol="Sn",
       adatom_coverage=0.20,
       material_type="slab",
       config=config,
       results_dir="results_demo",
       adatom_relaxation_mode="ionic_only",
   )

:func:`~metalsurfer.surface_prep.prepare_substrate` writes only one finalized
reference artifact under ``results_dir`` (no stale intermediate snapshots); for
the call above, that file is ``clean_Ru_Cu_25_slab_Sn20.xyz`` (stem
``clean_{host}_{guest}_{pct}_slab_{symbol}{adatom_pct}``).


Step-by-Step Preparation
------------------------

For fine-grained control, compose the helpers in :doc:`../api/surface_prep`.
The fast structural path skips MLIP relaxation (does **not** equilibrate ions):

.. code-block:: python

   from metalsurfer import AdsorptionConfig
   from metalsurfer.surface_prep import (
       create_slab_from_bulk,
       deposit_adatoms,
       finalize_substrate,
       substitute_alloy,
   )

   config = AdsorptionConfig()
   slab = create_slab_from_bulk(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       results_dir="results_demo",
       material_type="slab",
       config=config,
   )
   slab = substitute_alloy(
       slab, host_symbol="Ru", guest_symbol="Cu", guest_fraction=0.25, config=config
   )
   slab = deposit_adatoms(
       slab, adatom_symbol="Sn", coverage_fraction=0.20, config=config
   )
   substrate = finalize_substrate(slab, config, material_type="slab")

To score random alloy/adatom variants by energy and equilibrate the final slab
(matching ``prepare_substrate`` defaults), load a calculator and pass
``calculator=calculator`` before calling
:func:`~metalsurfer.surface_prep.relax_substrate`:

.. code-block:: python

   from metalsurfer.optimization import setup_single_model
   from metalsurfer.surface_prep import relax_substrate

   calculator, _ = setup_single_model(config.model_name, config.device)
   slab = substitute_alloy(
       slab, host_symbol="Ru", guest_symbol="Cu", guest_fraction=0.25,
       calculator=calculator, config=config,
   )
   slab = deposit_adatoms(
       slab, adatom_symbol="Sn", coverage_fraction=0.20,
       calculator=calculator, config=config, relaxation_mode="ionic_only",
   )
   slab = relax_substrate(slab, calculator, config, relaxation_mode="ionic_only")
   substrate = finalize_substrate(slab, config, material_type="slab")

``deposit_adatoms`` refreshes ASE ``FixAtoms`` after appending adatoms and
defaults ``min_adatom_separation`` to ``max(2.0 * r_cov, 1.5 * r_vdw)`` when
``None`` (preventing adjacent hollow-site clashes for light adatoms). Pass
``results_dir=None`` to suppress intermediate reference writes.


Relaxation presets for slab preparation
---------------------------------------

:func:`~metalsurfer.surface_prep.prepare_substrate`,
:func:`~metalsurfer.surface_prep.create_slab_from_bulk`,
:func:`~metalsurfer.surface_prep.deposit_adatoms`, and
:func:`~metalsurfer.surface_prep.relax_substrate` share four presets:

- ``"none"`` — no slab relaxation.
- ``"ionic_only"`` — relax atomic positions with fixed cell (default).
- ``"cell_only"`` — relax cell with fixed ions (requires stress; masks
  out-of-plane vacuum/shear on 2D slabs; rejected on 0D nanoparticles).
- ``"full"`` — relax ions and cell (requires stress; same 2D/0D rules).

Default UMA ``oc25`` does not expose stress; keep ``"ionic_only"`` or
``"none"`` unless using a stress-capable head. Configure defaults on
:class:`~metalsurfer.AdsorptionConfig` or override per call with
``slab_relaxation_*`` / ``adatom_relaxation_*`` kwargs:

.. code-block:: python

   config = AdsorptionConfig(
       slab_relaxation_mode="ionic_only",
       slab_relaxation_optimizer="lbfgs",  # lbfgs, bfgs, fire
       slab_relaxation_fmax=0.03,          # optional, falls back to config.fmax
       slab_relaxation_steps=250,
   )

The ``fmax <= max_force_convergence`` check applies only to placement ``fmax``,
not prep ``slab_relaxation_fmax`` or ``adatom_relaxation_fmax`` (which falls
back to ``slab_relaxation_fmax``, then ``fmax``).

The ``calculator`` argument is optional on ``substitute_alloy`` and
``deposit_adatoms``: without one, a valid modified slab is built without energy
scoring; with a ``TorchSimCalculator``, ``deposit_adatoms`` relaxes all
candidate variants in one batched ``ts.optimize()`` call and picks the lowest
energy. ``prepare_substrate`` loads a calculator automatically whenever a
relaxation stage needs it.

For structures loaded from file or ASE ``Atoms``, choose
``slab_relaxation_mode`` explicitly:

- ``"none"`` — keep published or campaign-produced coordinates (MOF CIFs, DFT
  slabs, hand-built small clusters like ``examples/ethene_pt12_binding_energy.py``,
  or saturation intermediate XYZs).
- ``"ionic_only"`` (default) — equilibrate newly cleaved bulk slabs or
  unrelaxed hand-built structures.

``relax_top_layer=True`` on ``prepare_substrate`` controls which substrate
atoms move **during adsorption**, not prep equilibration.


.. _large-adsorbates-in-plane-sizing:

Large adsorbates and in-plane sizing
------------------------------------

Campaign entry points validate the bare substrate only. Once conformers are
generated, :func:`~metalsurfer.surface_prep.validate_substrate_conformer_sizing`
checks the periodic cell against the maximum conformer pairwise distance plus
:attr:`~metalsurfer.AdsorptionConfig.min_pbc_image_separation` (default
``8`` Å), raising :exc:`~metalsurfer.GeometryValidationError` with the minimum
repeat factors if too small.

Expand periodic slabs or porous frameworks **during prep** with
:func:`~metalsurfer.surface_prep.resize_substrate_for_molecule` (using the
widest conformer set when screening multiple molecules):

.. code-block:: python

   from metalsurfer import AdsorptionConfig
   from metalsurfer.conformers import create_conformers_from_smiles
   from metalsurfer.surface_prep import prepare_substrate, resize_substrate_for_molecule

   config = AdsorptionConfig(seed=42)
   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       supercell=(2, 2, 1),
       material_type="slab",
       config=config,
       results_dir="results_demo",
   )

   conformer_pack = create_conformers_from_smiles("c1ccc2ccccc2c1", config=config)
   if conformer_pack is None:
       raise RuntimeError("conformer generation failed")
   conformers, _ = conformer_pack

   substrate = resize_substrate_for_molecule(substrate, conformers, config)

For ``material_type="nanoparticle"`` (``pbc=False``), use a vacuum box large
enough for the cluster plus adsorbate extent rather than periodic repeats.


Slab freeze during adsorption and saturation
--------------------------------------------

Prep equilibration and adsorption freeze are **separate stages**:

1. **Prep equilibration** (:func:`~metalsurfer.surface_prep.prepare_substrate`):
   ``slab_relaxation_mode`` equilibrates ionic positions via TorchSim
   ``ts.optimize()`` (falling back to ASE for plain calculators, non-``FixAtoms``
   constraints, or 2D masked cell relaxation) to produce the ``E(slab)`` reference.
2. **Prep finalize:** ``relax_top_layer``, ``freeze_symbols``, and
   ``top_layer_tolerance`` are written to ASE ``FixAtoms`` via
   :func:`~metalsurfer.surface_prep.apply_surface_constraints`.
3. **Adsorption / saturation:** TorchSim reads those frozen indices from the
   substrate reference and logs frozen vs mobile counts at workflow start.

Default
~~~~~~~

By default (``relax_top_layer=False``), every substrate atom is frozen during
placement relaxation — the standard choice for rigid-surface binding energies.

Surface relaxation shortcut
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Setting ``relax_top_layer=True`` keeps interior atoms fixed while freeing
surface atoms according to ``material_type`` and ``top_layer_tolerance``:

+--------------------+---------------------------------------------------------+
| ``material_type``  | Atoms left free during placement relaxation             |
+====================+=========================================================+
| ``"slab"``         | Height-clustered outermost dense substrate layer (after |
|                    | peeling sparse decorations and chemically disjoint      |
|                    | adsorbate overlayers) plus all atoms within             |
|                    | ``top_layer_tolerance`` of or above that layer          |
|                    | (e.g. ``top_layer_tolerance≈2.1`` Å frees ~2 Cu(111)    |
|                    | layers on a 4-layer slab).                              |
+--------------------+---------------------------------------------------------+
| ``"nanoparticle"`` | Outermost shell (within tolerance of max COM distance)  |
+--------------------+---------------------------------------------------------+
| ``"porous"``       | Pore-wall atoms within ``top_layer_tolerance`` of each  |
|                    | pore site's nearest framework distance                  |
+--------------------+---------------------------------------------------------+

If the policy would freeze no atoms, prep warns and freezes the whole substrate
instead.

Manual constraints & fully mobile substrates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~metalsurfer.surface_prep.finalize_substrate` preserves pre-existing
``FixAtoms`` unless an explicit freeze-policy kwarg is passed, always preserves
non-``FixAtoms`` constraints, and attaches default ``FixAtoms`` when none are
present. For a deliberately mobile substrate, clear ASE constraints before
``run_*`` (campaigns warn when ``FixAtoms`` is absent rather than auto-freezing).
Freeze knobs stay on prep helpers, not on :class:`~metalsurfer.AdsorptionConfig`
or ``run_*``.

Symbol-specific freeze
~~~~~~~~~~~~~~~~~~~~~~

Passing ``freeze_symbols=[...]`` freezes only the listed elements. Keep
``relax_top_layer=False`` (the default) when using ``freeze_symbols`` —
combining non-empty ``freeze_symbols`` with ``relax_top_layer=True`` raises
``ValueError``.

In saturation, ``FixAtoms`` on the prepared starting slab stays fixed as new
adsorbates accumulate, while earlier committed saturation units remain free to
relax in later steps. After adatom deposition, compare structures against the
finalized post-prep reference (e.g. ``clean_Ru_Cu_25_slab_Sn20``).

Site cut vs freeze (pre-covered substrates)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Site enumeration, occupancy, and topology checks use a **site-base prefix**,
whereas freeze constraints default to the full prepared substrate:

.. code-block:: python

   from metalsurfer import run_saturation

   covered = prepare_substrate(
       slab=covered_atoms,
       material_type="slab",
       config=config,
       slab_relaxation_mode="none",
   )
   # Prep already attached FixAtoms on the full covered slab.
   run_saturation(
       substrate=covered,
       molecules=[("[H][H]", "H2")],
       config=config,
       process_kwargs={"base_slab_for_sites_n": n_terrace},  # or base_slab_for_sites=prefix
   )

``base_slab_for_sites_n`` / ``base_slab_for_sites`` set only the site cut
(index-explicit; no element heuristics). Optional ``base_slab_for_frozen``
overrides freeze constraints; when it is the only key, its length also sets the
site cut. See :ref:`large-adsorbates-in-plane-sizing` for supercell expansion.
