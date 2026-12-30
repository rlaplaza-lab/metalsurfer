Run-Mode Functions
==================

These are the canonical high-level entry points for adsorption screening.
All are importable directly from :mod:`metalsurfer`.

Substrates must be campaign-ready: pass a prepared
:class:`~metalsurfer.surface_prep.Substrate` via ``substrate=`` (bare ASE
``Atoms`` are rejected). ``material_type`` must match the ASE PBC mask
(slab ``[T,T,F]``, nanoparticle ``[F,F,F]``, porous ``[T,T,T]``), plus slab
alignment when applicable and (typically) ASE ``FixAtoms`` from prep. Freeze
policy is prep-only — not via ``AdsorptionConfig`` or these ``run_*`` kwargs.
Omitting FixAtoms is allowed (campaigns warn; the substrate stays fully mobile).
Use :func:`~metalsurfer.surface_prep.prepare_substrate` or
:func:`~metalsurfer.surface_prep.finalize_substrate` as described in
:doc:`../guides/surface_engineering`. For advanced embedders that only need
validation, see :func:`~metalsurfer.surface_prep.accept_substrate_for_api` on
the surface-prep API page.

The Python ``run_*`` functions accept ``write_settings=True`` (default) to write
``run_metadata.json``; set ``write_settings=False`` to suppress it. When both
``save_results=False`` and ``write_settings=False`` (and debug structure flags
are off), no results directories are created on disk. ``surface_type`` and
molecule names must be safe single-segment path labels (non-empty, at most
200 UTF-8 bytes, without path separators or ``.`` / ``..``).
:func:`~metalsurfer.run_campaign` exposes ``skip_existing``, ``save_results``,
``write_settings``, ``run_metadata_out``, ``process_kwargs``, and
``system_name`` (forwarding them to the selected runner).

BO vs non-BO is chosen by **which function you call** (or the YAML
``campaign`` field below)—not by a flag on
:class:`~metalsurfer.AdsorptionConfig`. Config only holds nested BO
hyperparameters (``config.bo`` / ``config.bo.transfer``). Flat ``bo_*``
constructor and YAML keys are rejected—use nested ``bo:`` / ``bo.transfer:``.

YAML campaigns
--------------

Load a campaign document and dispatch with the Python API. Full schema,
limitations, and demo YAML files: :doc:`../guides/yaml_campaigns`
(also ``scripts/campaigns/`` and ``tests/fixtures/campaigns/``)::

   from metalsurfer import load_campaign_yaml, run_campaign

   document = load_campaign_yaml("path/to/campaign.yaml")
   result = run_campaign(document)

The top-level ``campaign`` key selects the runner:

================== ==========================================
``campaign`` value Python entry point
================== ==========================================
``adsorption``     :func:`~metalsurfer.run_adsorption`
``adsorption_bo``  :func:`~metalsurfer.run_adsorption_bo`
``saturation``     :func:`~metalsurfer.run_saturation`
``saturation_bo``  :func:`~metalsurfer.run_saturation_bo`
================== ==========================================

``config:`` maps onto :class:`~metalsurfer.AdsorptionConfig` fields. Put
Bayesian hyperparameters under a nested ``bo:`` block (flat ``bo_*`` keys
are rejected). ``bo_enabled`` is not a config field; ``material_type``
belongs under ``substrate:``.

.. autofunction:: metalsurfer.load_campaign_yaml

.. autoclass:: metalsurfer.CampaignDocument
   :members:
   :undoc-members:

.. autofunction:: metalsurfer.run_campaign

Standard Screening
------------------

.. autofunction:: metalsurfer.run_adsorption

Bayesian Screening
------------------

.. autofunction:: metalsurfer.run_adsorption_bo

Sequential Saturation
---------------------

``config`` is required. ``surface_type`` defaults to ``"manual"`` (results
land under ``results_manual/``). Pass ``surface_type`` explicitly in production
scripts.

.. autofunction:: metalsurfer.run_saturation

Bayesian Saturation
-------------------

``config`` is required, as for :func:`~metalsurfer.run_saturation`.
``surface_type`` defaults to ``"manual"``.

.. autofunction:: metalsurfer.run_saturation_bo

Placement helpers
-----------------

Public entry points for enumerating placement specs and materializing a single
pose from a :class:`~metalsurfer.models.PlacementSpec`. See
:doc:`../guides/architecture` for the placement pipeline.

.. autofunction:: metalsurfer.enumerate_placement_specs

.. autofunction:: metalsurfer.generate_placement_from_spec

Results directories
-------------------

.. autofunction:: metalsurfer.results_dir_for

Logging
-------

.. autofunction:: metalsurfer.configure_logging

Calculator cell size
--------------------

Periodic cells must meet a minimum *c* length for calculator compatibility.

.. autodata:: metalsurfer.MIN_CALCULATOR_CELL_C_ANG
   :annotation:
