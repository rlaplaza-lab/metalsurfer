Run-Mode Functions
==================

.. py:module:: metalsurfer

Canonical high-level entry points for adsorption screening, all importable
directly from ``metalsurfer``.

Every ``run_*`` runner requires a prepared
:class:`~metalsurfer.surface_prep.Substrate` via ``substrate=`` (bare ASE
``Atoms`` are rejected; freeze policy is prep-only — see
:doc:`../guides/surface_engineering`). BO vs standard mode is chosen by which
runner you call (or the YAML ``campaign`` key), not a flag on
:class:`~metalsurfer.AdsorptionConfig` (see :doc:`../guides/configuration`).
``surface_type`` and molecule names must be safe single-segment path labels
(non-empty, ≤ 200 UTF-8 bytes, no separators or ``.`` / ``..``); setting both
``save_results=False`` and ``write_settings=False`` creates no results
directories.

YAML campaigns
--------------

Load a campaign document and dispatch with :func:`~metalsurfer.run_campaign`.
Full schema and demo files: :doc:`../guides/yaml_campaigns` (also
``scripts/campaigns/`` and ``tests/fixtures/campaigns/``):

.. code-block:: python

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

``config:`` maps onto :class:`~metalsurfer.AdsorptionConfig` fields with BO
hyperparameters nested under ``bo:`` / ``bo.transfer:`` (flat ``bo_*`` keys
are rejected); ``material_type`` belongs under ``substrate:``.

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

``config`` is required; ``surface_type`` defaults to ``"default"`` (pass it
explicitly in production scripts).

.. autofunction:: metalsurfer.run_saturation

Bayesian Saturation
-------------------

``config`` is required; ``surface_type`` defaults to ``"default"``.

.. autofunction:: metalsurfer.run_saturation_bo

Placement helpers
-----------------

Public entry points for enumerating placement specs and materializing a single
pose from a :class:`~metalsurfer.models.PlacementSpec`. See
:doc:`../guides/architecture_sites_placement` for the placement pipeline.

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
