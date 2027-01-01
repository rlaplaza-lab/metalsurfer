Surface Engineering
===================

The surface can be prepared programmatically before any run mode.
Alloy substitution is applied first, then adatom deposition if both are
used.


Slab Geometry
-------------

For ``material_type="slab"``, metalsurfer uses a bottom-anchored layout:

- substrate atoms start at ``min(z) ≈ 0``
- the adsorption surface is at ``max(z)``
- empty space (vacuum) lies only in +z above the surface

:func:`~metalsurfer.surface_prep.create_slab_from_bulk`,
:func:`~metalsurfer.surface_prep.create_slab_from_atoms`, and
:func:`~metalsurfer.surface_prep.prepare_substrate` apply z alignment during
**prep** (not inside campaign APIs): :func:`~metalsurfer.surface_prep.ensure_slab_z_alignment`
unwraps slabs straddling the periodic ``c``-face before bottom-anchoring, and
frozen-substrate displacement checks measure minimum-image displacements under
PBC. Campaign entry points validate geometry and PBC but do not rewrite
constraints or resize the cell.


Campaign-ready substrates
-------------------------

Before ``run_*``, prepare the substrate with
:func:`~metalsurfer.surface_prep.prepare_substrate` (helpers:
:mod:`metalsurfer.surface_prep`, :doc:`../api/surface_prep`). Prep
equilibrates ions, sets PBC, attaches freeze constraints, and validates.
Campaign APIs check geometry again but do not re-relax or re-freeze.

A prepared :class:`~metalsurfer.surface_prep.Substrate` has:

- Required ``material_type`` (``"slab"``, ``"nanoparticle"``, or ``"porous"``)
- Equilibrated ions (default ``slab_relaxation_mode="ionic_only"``), or
  ``"none"`` when a published geometry must not move
- PBC matching that ``material_type`` (slab ``[T,T,F]``, porous
  ``[T,T,T]``, nanoparticle ``[F,F,F]``); a mismatch raises rather than
  rewriting flags
- For slabs, bottom-anchored layout (``min(z) ≈ 0``)
- ASE ``FixAtoms`` (default: freeze the whole substrate;
  ``relax_top_layer=True`` frees a surface band)
- Enough in-plane cell for the adsorbate (see
  :func:`~metalsurfer.surface_prep.resize_substrate_for_molecule` when needed)


One-Call Preparation
--------------------

:func:`~metalsurfer.surface_prep.prepare_substrate` combines slab construction,
alloy substitution, and adatom deposition into a single convenience call:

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

:func:`~metalsurfer.surface_prep.prepare_substrate` writes only a single
finalized reference artifact under ``results_dir`` (no stale intermediate slab
or alloy snapshots); for the combined alloy + adatom call above, that file is
``clean_Ru_Cu_25_slab_Sn20.xyz`` (stem
``clean_{host}_{guest}_{pct}_slab_{symbol}{adatom_pct}``).


Step-by-Step Preparation
------------------------

For more control, use the individual helpers from :mod:`metalsurfer.surface_prep`.

Fast structural modification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
       slab,
       host_symbol="Ru",
       guest_symbol="Cu",
       guest_fraction=0.25,
       config=config,
   )

   slab = deposit_adatoms(
       slab,
       adatom_symbol="Sn",
       coverage_fraction=0.20,
       config=config,
   )

   substrate = finalize_substrate(slab, config, material_type="slab")

``deposit_adatoms`` refreshes ASE ``FixAtoms`` after appending adatoms so
stale base-slab freeze indices do not leave adatoms mobile, and defaults
``min_adatom_separation`` to ``max(2.0 * r_cov, 1.5 * r_vdw)`` when ``None``
(preventing adjacent hollow-site clashes for light adatoms such as H, O, and
N). ``create_slab_from_bulk``, ``substitute_alloy``, and ``deposit_adatoms``
all accept ``results_dir=None`` to suppress intermediate reference writes.
Prefer ``finalize_substrate`` / ``prepare_substrate`` when you need a
non-default freeze band (``relax_top_layer=True``).

This fast path calls :func:`~metalsurfer.surface_prep.finalize_substrate` without
:func:`~metalsurfer.surface_prep.relax_substrate`, so it does **not** equilibrate
ionic positions. Use the energy-ranked variant below (or
:func:`~metalsurfer.surface_prep.prepare_substrate`) when you need the default
``ionic_only`` reference geometry.

Energy-ranked variant selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from metalsurfer import AdsorptionConfig
   from metalsurfer.optimization import setup_single_model
   from metalsurfer.surface_prep import (
       create_slab_from_bulk,
       deposit_adatoms,
       finalize_substrate,
       relax_substrate,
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
   calculator, _ = setup_single_model(config.model_name, config.device)

   slab = substitute_alloy(
       slab,
       host_symbol="Ru",
       guest_symbol="Cu",
       guest_fraction=0.25,
       calculator=calculator,
       config=config,
   )

   slab = deposit_adatoms(
       slab,
       adatom_symbol="Sn",
       coverage_fraction=0.20,
       calculator=calculator,
       config=config,
       relaxation_mode="ionic_only",
   )

   slab = relax_substrate(slab, calculator, config, relaxation_mode="ionic_only")
   substrate = finalize_substrate(slab, config, material_type="slab")

Relaxation presets for slab preparation
---------------------------------------

:func:`~metalsurfer.surface_prep.prepare_substrate`,
:func:`~metalsurfer.surface_prep.create_slab_from_bulk`,
:func:`~metalsurfer.surface_prep.deposit_adatoms`, and
:func:`~metalsurfer.surface_prep.relax_substrate` share relaxation presets:

- ``"none"``: no slab relaxation.
- ``"ionic_only"``: relax atomic positions with fixed cell (default).
- ``"cell_only"``: relax cell with ionic coordinates constrained (requires stress;
  masks out-of-plane vacuum/shear on 2D slabs and is rejected on 0D nanoparticles).
- ``"full"``: relax both ionic coordinates and cell (requires stress; masks
  out-of-plane vacuum/shear on 2D slabs and is rejected on 0D nanoparticles).

Default UMA ``oc25`` does not expose stress; use ``"ionic_only"`` (or
``"none"``) unless you switch to a stress-capable model.

Set defaults once on :class:`~metalsurfer.AdsorptionConfig` or pass explicit
``slab_relaxation_*`` / ``adatom_relaxation_*`` kwargs to
:func:`~metalsurfer.surface_prep.prepare_substrate`:

.. code-block:: python

   config = AdsorptionConfig(
       slab_relaxation_mode="ionic_only",
       slab_relaxation_optimizer="lbfgs",  # lbfgs, bfgs, fire
       slab_relaxation_fmax=0.03,          # optional, falls back to config.fmax
       slab_relaxation_steps=250,
   )

The ``fmax <= max_force_convergence`` check applies only to placement ``fmax``
(not prep ``slab_relaxation_fmax`` or ``adatom_relaxation_fmax``), and
``adatom_relaxation_fmax=None`` falls back to ``config.slab_relaxation_fmax``
(and then ``config.fmax``).

The ``calculator`` argument is **optional** for both
:func:`~metalsurfer.surface_prep.substitute_alloy` and
:func:`~metalsurfer.surface_prep.deposit_adatoms`:

- Without a calculator: a valid modified slab is created (fast structural
  modification).
- With a calculator: random variants are energy-scored and the
  lowest-energy variant is selected (for :class:`~metalsurfer.optimization.TorchSimCalculator`,
  :func:`~metalsurfer.surface_prep.deposit_adatoms` relaxes all candidate variants
  in a single batched ``ts.optimize()`` call and reuses the converged energies
  directly).

:func:`~metalsurfer.surface_prep.prepare_substrate` loads a calculator
automatically when any relaxation stage needs it.

Use separate relaxation presets for bulk slab creation vs adatom deposition:

.. code-block:: python

   substrate = prepare_substrate(
       bulk_id="mp-81",
       miller_indices=(1, 1, 1),
       adatom_symbol="Au",
       adatom_coverage=0.20,
       material_type="slab",
       config=config,
       adatom_relaxation_mode="ionic_only",
   )

For structures loaded from file or ASE ``Atoms``, choose ``slab_relaxation_mode``
explicitly:

- ``"none"`` — keep published or campaign-produced coordinates (MOF CIF,
  paper DFT slabs, graphene-oxide models, saturation intermediate XYZ). Used by
  ``examples/co2_mof_binding_energy.py``, ``examples/camphor_cu111_binding_energy.py``,
  ``examples/ethene_pt12_binding_energy.py`` (hand-built Pt₁₂ cluster — unrestricted
  ionic prep can distort small nanoparticles),
  ``scripts/furanics_go*_binding_energy.py``, and
  ``scripts/vanillin_on_h_saturated_ni111.py`` for the loaded slab.
- ``"ionic_only"`` (default) — equilibrate unequilibrated bulk-derived slabs or
  other hand-built ``Atoms`` before campaigns when the geometry should relax.

``relax_top_layer=True`` on ``prepare_substrate`` controls which substrate atoms
move **during adsorption**, not prep equilibration (e.g. top GO layer or
H-covered Ni surface).


.. _large-adsorbates-in-plane-sizing:

Large adsorbates and in-plane sizing
------------------------------------

Campaign entry points validate the substrate geometry only — they do **not** know
adsorbate size yet. Once conformers are generated for a molecule,
:func:`~metalsurfer.surface_prep.validate_substrate_conformer_sizing` (via the
shared molecule preamble in ``workflow/shared.py``) re-validates the slab using
the maximum pairwise distance across conformers (the **molecule diameter**) plus
:attr:`~metalsurfer.AdsorptionConfig.min_pbc_image_separation` (default 8 Å).
If the periodic cell is too small, screening raises
:exc:`~metalsurfer.GeometryValidationError` with the minimum
``(nx, ny, 1)`` (slab) or ``(nx, ny, nz)`` (porous) repeat factors needed.

For periodic slabs and porous frameworks, expand the substrate **during prep**
(after conformer generation, before ``run_*``) with
:func:`~metalsurfer.surface_prep.resize_substrate_for_molecule`:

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

   smiles = "c1ccc2ccccc2c1"  # naphthalene — example of a wider adsorbate
   conformer_pack = create_conformers_from_smiles(smiles, config=config)
   if conformer_pack is None:
       raise RuntimeError("conformer generation failed")
   conformers, _ = conformer_pack

   substrate = resize_substrate_for_molecule(substrate, conformers, config)

   # substrate is ready for run_adsorption / run_saturation

When a campaign screens several molecules, resize against the **largest**
conformer set (widest diameter) so every adsorbate passes validation.

For ``material_type="nanoparticle"``, periodic images do not interact
(``pbc=False``); use a vacuum box large enough for the cluster plus the
adsorbate extent instead of in-plane supercell repeats.


Slab freeze during adsorption and saturation
--------------------------------------------

Prep equilibration and adsorption freeze are **separate stages**:

1. **Prep** (:func:`~metalsurfer.surface_prep.prepare_substrate`): ``slab_relaxation_mode`` (default
   ``"ionic_only"``) equilibrates substrate **ionic positions** via TorchSim
   ``ts.optimize()`` (with automatic ASE fallback for plain ASE calculators,
   non-``FixAtoms`` constraints, or 2D masked slab cell relaxation).
   The returned structure is the optimized reference for ``E(slab)``.
2. **Prep (finalize):** ``relax_top_layer``, ``freeze_symbols``, and
   ``top_layer_tolerance`` prep kwargs are written to ASE ``FixAtoms`` via
   :func:`~metalsurfer.surface_prep.apply_surface_constraints`.
3. **Adsorption / saturation:** TorchSim reads those frozen indices from the
   substrate reference (``frozen_indices_from_constraints``). Campaign APIs
   log which substrate atoms are frozen vs free at workflow start.

Default
~~~~~~~
(``relax_top_layer=False``): every substrate atom is frozen during
placement relaxation — the standard choice for rigid-surface binding energies.

Surface relaxation shortcut
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
(``relax_top_layer=True``): interior atoms stay
fixed; which atoms remain free depends on the substrate
``material_type`` and ``top_layer_tolerance``:

+--------------------+---------------------------------------------------------+
| ``material_type``  | Atoms left free during placement relaxation             |
+====================+=========================================================+
| ``"slab"``         | Height-clustered outermost dense substrate layer (after |
|                    | peeling sparse decorations and chemically disjoint      |
|                    | adsorbate overlayers) plus all atoms within             |
|                    | ``top_layer_tolerance`` of or above that layer.         |
|                    | Distinct from the stepped site-discovery mask; e.g.     |
|                    | ``top_layer_tolerance≈2.1`` Å frees ~2 Cu(111) layers   |
|                    | on a 4-layer slab.                                      |
| ``"nanoparticle"`` | Outermost shell (within tolerance of max COM distance)  |
| ``"porous"``       | Pore-wall atoms within ``top_layer_tolerance`` of each  |
|                    | pore site's nearest framework distance                  |
+--------------------+---------------------------------------------------------+

If the policy would freeze no atoms, prep warns and freezes the entire substrate
instead. Use for workflows where the surface should restructure with the
adsorbate (e.g. graphene oxide slabs, H-saturated surfaces, flexible pore
mouths, camphor/Cu(111) with two free Cu layers). For catalyst descriptors and
rigid binding energies, keep the default.

Deliberate fully mobile substrate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Skip
:func:`~metalsurfer.surface_prep.apply_surface_constraints` (or clear ASE
constraints on the prepared ``Atoms``) before ``run_*``. Campaign APIs only
**warn** when FixAtoms are missing; they do not auto-attach freeze constraints.
Freeze knobs stay on prep helpers — not on :class:`~metalsurfer.AdsorptionConfig`
or ``run_*`` arguments.

Manual constraints
~~~~~~~~~~~~~~~~~~

Attach your own ASE ``FixAtoms`` (or other constraints) to the substrate before
calling campaign APIs, or call lower-level helpers and finalize with custom
constraints instead of ``relax_top_layer``.
:func:`~metalsurfer.surface_prep.finalize_substrate` preserves pre-existing
``FixAtoms`` unless an explicit freeze-policy argument (``relax_top_layer``,
``freeze_symbols``, or ``top_layer_tolerance``) is passed, always preserves
non-``FixAtoms`` constraints, and still attaches default ``FixAtoms`` when no
``FixAtoms`` constraint is present.

Symbol-specific freeze
~~~~~~~~~~~~~~~~~~~~~~
(``freeze_symbols=[...]``): only listed elements are frozen. Set
``relax_top_layer=False`` (the default) when using ``freeze_symbols`` —
combining non-empty ``freeze_symbols`` with ``relax_top_layer=True`` raises
``ValueError``.

Saturation stores the prepared covered slab once as the growing start and the
default freeze reference; ``FixAtoms`` indices on that structure stay fixed as
later saturation adsorbates accumulate. Earlier committed saturation units may
relax in later steps. After adatom deposition (or alloy + adatoms), compare
structures to the finalized post-prep reference (e.g. ``clean_slab_Au20`` or
``clean_Ru_Cu_25_slab_Sn20``), not an earlier pre-deposition snapshot.

Site cut vs freeze (pre-covered substrates)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Site/occupancy/topology use a **site-base prefix**; freeze uses the prepared
substrate by default. These are separate:

.. code-block:: python

   covered = prepare_substrate(
       slab=covered_atoms,
       material_type="slab",
       config=config,
       slab_relaxation_mode="none",
   )
   # Prep already attached FixAtoms on the full covered slab.
   run_saturation(
       substrate=covered,
       molecules=[("HH", "H2")],
       config=config,
       process_kwargs={"base_slab_for_sites_n": n_terrace},  # or base_slab_for_sites=prefix
   )

``base_slab_for_sites_n`` / ``base_slab_for_sites`` set only the site cut
(index-explicit; no element heuristics). Optional ``base_slab_for_frozen``
overrides freeze constraints; when it is the only key, its length is also the
site cut (adsorption-style dual use).

See :ref:`large-adsorbates-in-plane-sizing` for when and how to expand the
in-plane cell for wide adsorbates.
