Quick Start
===========

Core idea
---------

Give Metalsurfer a prepared material structure (slab, nanoparticle, or porous
framework) and one or more molecules as SMILES. Surface prep equilibrates and
freezes the substrate; Metalsurfer places conformers, batch-relaxes them with
an MLIP, and ranks survivors by adsorption energy.

Four campaign entry points cover the standard workflows:

- :func:`~metalsurfer.run_adsorption` — standard screening
- :func:`~metalsurfer.run_adsorption_bo` — Bayesian placement search
- :func:`~metalsurfer.run_saturation` — sequential coverage
- :func:`~metalsurfer.run_saturation_bo` — Bayesian saturation

``material_type`` is required on the substrate and must match ASE PBC
(:doc:`configuration`); ``surface_type`` on ``run_*`` is only the results
folder name. Prefer YAML files? See :doc:`yaml_campaigns`.


Installation
------------

Requires **Python 3.12+**.

.. code-block:: bash

   pip install metalsurfer
   pip install "metalsurfer[mlip]"          # campaigns & examples
   pip install -e ".[mlip]"                 # editable clone
   pip install -e ".[mlip,dev]"             # + ruff/mypy/pytest
   pip install -e ".[docs]"                 # Sphinx

Build HTML docs locally with ``cd docs && make html``. Contributor linting,
tests, and CI parity: :doc:`development`.


Runnable Examples
-----------------

Demos under ``examples/`` cover nanoparticles, porous frameworks, slabs,
dissociative H₂, competitive saturation, and Bayesian search:

.. code-block:: bash

   python examples/ethene_pt12_binding_energy.py
   python examples/ethene_ru55_binding_energy.py
   python examples/h2_pt13_binding_energy.py
   python examples/co2_mof_binding_energy.py
   python examples/ethene_ru_slab_binding_energy.py
   python examples/h2_ru_slab_binding_energy.py
   python examples/water_oh_rutile_saturation.py
   python examples/camphor_cu111_binding_energy.py   # BO benchmark; ~15 GB GPU


Standard Screening
------------------

Prepare a :class:`~metalsurfer.surface_prep.Substrate` once (bare ASE ``Atoms``
are rejected by ``run_*``), then call :func:`~metalsurfer.run_adsorption` for a
typed :class:`~metalsurfer.BindingCampaignResult`:

.. code-block:: python

   from metalsurfer import AdsorptionConfig, prepare_substrate, run_adsorption

   config = AdsorptionConfig(
       seed=42,
       num_conformers=8,
       num_placements=80,  # omit on a GPU to autotune to parallel capacity
   )

   substrate = prepare_substrate(
       bulk_id="mp-33",
       miller_indices=(0, 0, 1),
       material_type="slab",
       config=config,
       results_dir="results_Ru0001",
   )

   result = run_adsorption(
       substrate=substrate,
       molecules=[("CC", "ethane"), ("C=C", "ethene"), ("C#C", "acetylene")],
       config=config,
       surface_type="Ru0001",
   )

   for summary in result.molecule_summaries:
       print(summary.molecule, summary.best_adsorption_energy)

Pass a CSV path (optional ``smiles,molecule`` header) instead of a list to
screen a file directly:

.. code-block:: python

   result = run_adsorption(
       substrate=substrate,
       molecules="molecules.csv",
       config=config,
       surface_type="Ru0001",
   )
   print(result.format_summary(title="Binding summary", results_dir="results_Ru0001"))

By default, ``skip_existing=True`` skips molecules already present in
``adsorption_energies_detailed.csv`` after checking ``context_hash`` (a
settings mismatch raises ``ValueError``). Pass ``skip_existing=False`` to
re-screen and prune stale rows/artifacts for those molecules, or choose a new
``surface_type``. Leave ``write_settings=True`` (default) so campaigns emit
``run_metadata.json``.

- **Existing ASE slab or pre-relaxed structure?** Pass ``slab=slab_atoms`` to
  :func:`~metalsurfer.surface_prep.prepare_substrate`, or set
  ``slab_relaxation_mode="none"`` and call
  :func:`~metalsurfer.surface_prep.finalize_substrate` to keep published
  coordinates fixed. See :doc:`surface_engineering` for bulk, alloy, adatom,
  and freeze workflows.
- **Dissociative adsorbates (e.g. H₂)?** Set
  ``enable_dissociative_placement=True`` and ``skip_topology_check=True`` on
  ``AdsorptionConfig`` (see :doc:`configuration` and
  ``examples/h2_ru_slab_binding_energy.py``).


Bayesian Screening
------------------

Swap :func:`~metalsurfer.run_adsorption` for
:func:`~metalsurfer.run_adsorption_bo` to guide placement selection with a
surrogate (defaults: ``gradient_boost``, EI acquisition, GPU-autotuned batch
sizes):

.. code-block:: python

   from metalsurfer import run_adsorption_bo

   result = run_adsorption_bo(
       substrate=substrate,
       molecules=[("O=C=O", "co2"), ("O", "water")],
       config=config,
       surface_type="Ru0001_bo",
   )

Tune surrogate, batch budget, and transfer settings under ``config.bo`` /
``config.bo.transfer`` — see :doc:`configuration` and :doc:`../api/config`.


Sequential Saturation
---------------------

Use :func:`~metalsurfer.run_saturation` (or
:func:`~metalsurfer.run_saturation_bo` for BO-guided coverage) to repeatedly
commit the best-binding configuration onto the growing slab until adsorption is
no longer favorable or no valid sites remain:

.. code-block:: python

   from metalsurfer import MultiMolSaturationRunResult, run_saturation

   campaign = run_saturation(
       substrate=substrate,
       molecules="molecules.csv",
       config=config,
       surface_type="Ru0001_sat",
   )

   for entry in campaign.runs:
       label = entry.molecules if isinstance(entry, MultiMolSaturationRunResult) else entry.molecule
       print(label, entry.n_molecules_at_saturation)

With ``skip_existing=True`` (default), molecules already listed in
``saturation_summary.csv`` are skipped. When printing completion reports, pass
``write_vasp_inputs=config.write_vasp_inputs`` to
:meth:`~metalsurfer.SaturationCampaignResult.format_completion`.

For competitive multi-molecule saturation (``multi_molecule_saturation=True``),
joint n-tuplet steps (``saturation_molecules_per_step > 1``), and reservoir
thermodynamics (``saturation_temperature`` / ``saturation_pressure`` /
``saturation_activities``), see :doc:`configuration`,
``examples/water_oh_rutile_saturation.py``, and the CPU-friendly tutorial
``scripts/tutorials/water_oh_pt4_saturation.py``.


Nanoparticle
------------

For a finite cluster, set ``pbc=False``, pass ``material_type="nanoparticle"``,
and typically keep ``slab_relaxation_mode="none"`` for hand-built clusters:

.. code-block:: python

   from ase import Atoms
   from metalsurfer import AdsorptionConfig, prepare_substrate, run_adsorption

   cluster_config = AdsorptionConfig(seed=42, slab_relaxation_mode="none")
   cluster_atoms = Atoms(
       "Pt4",
       positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.2, 0], [3.75, 2.2, 0]],
       cell=[20, 20, 20],
       pbc=False,
   )
   cluster = prepare_substrate(
       slab=cluster_atoms,
       material_type="nanoparticle",
       config=cluster_config,
       results_dir="results_pt4_nanoparticle",
   )
   result = run_adsorption(
       substrate=cluster,
       molecules=[("C=C", "ethene")],
       config=cluster_config,
       surface_type="pt4_nanoparticle",
   )

See ``examples/ethene_pt12_binding_energy.py`` and
``examples/co2_mof_binding_energy.py`` (``material_type="porous"``) for full
3D-surface examples.
