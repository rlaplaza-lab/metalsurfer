Result Models
=============

These dataclasses represent the typed outputs returned by the run-mode
functions and workflow helpers. Types prefixed with ``models.`` / ``workflow.`` /
``ml.`` are documented at their defining module; all are part of the supported
public API.

Campaign Results
----------------

.. autoclass:: metalsurfer.BindingCampaignResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.MoleculeCampaignSummary
   :members:
   :undoc-members:

Screening Results
-----------------

.. autoclass:: metalsurfer.ScreeningResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.ScreeningRunResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.MoleculeSummary
   :members:
   :undoc-members:

Saturation Results
------------------

.. autoclass:: metalsurfer.SaturationStepResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.SaturationCampaignResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.SaturationRunResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.MultiMolSaturationStepResult
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.MultiMolSaturationRunResult
   :members:
   :undoc-members:

Reference Energies
------------------

.. autoclass:: metalsurfer.ReferenceEnergies
   :members:
   :undoc-members:

Placement specifications
------------------------

.. autoclass:: metalsurfer.models.PlacementSpec
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.models.PlacementDescriptor
   :members:
   :undoc-members:

Bayesian transfer bookkeeping
-----------------------------

Embedded on :attr:`~metalsurfer.SaturationStepResult.transfer` and
:attr:`~metalsurfer.MultiMolSaturationStepResult.transfer_by_molecule`.
CSV exports still flatten to stable ``bo_transfer_*`` column names.

.. autoclass:: metalsurfer.models.BOStepMemory
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.models.BOTransferInfo
   :members:
   :undoc-members:

Workflow screen outcome
-----------------------

Returned by mid-level ``process_molecule`` /
``process_molecule_bayesian`` (campaign APIs consume these internally).

.. autoclass:: metalsurfer.workflow.MoleculeScreenOutcome
   :members:
   :undoc-members:

Failure reporting
-----------------

Structured failure summaries attached to
:attr:`~metalsurfer.workflow.MoleculeScreenOutcome.failure_summary` and
joint-tuplet outcomes live in :mod:`metalsurfer.reporting`.

.. autoclass:: metalsurfer.reporting.FailureSummary
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.ConformerFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.ReferenceFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.PlacementFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.BOPlacementFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.OptimizationFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.ValidationFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.BOValidationFailure
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.reporting.FilterFailure
   :members:
   :undoc-members:

Exceptions
----------

.. autoexception:: metalsurfer.GeometryValidationError

.. autoexception:: metalsurfer.DependencyMissingError

.. autoexception:: metalsurfer.OptimizationError

ML helpers
----------

``PlacementRecord`` (in :mod:`metalsurfer.ml.schema`) stores geometry as a
nested :class:`~metalsurfer.models.PlacementDescriptor` plus energies,
labels, and :class:`~metalsurfer.ml.schema.ComputationContext`. Absolute
Cartesian pose (``x_abs`` / ``y_abs`` / ``z_abs`` / ``surface_ref_z_abs``)
and quaternion components are required — missing values raise rather than
inventing identity or zeros. Energies, ``distance``, ``smiles``, and ``surface_id`` are required on load
(``converged`` defaults to ``True`` when omitted). Lean CSV rows omit ``ctx_*`` and ``initial_*`` but require ``context_hash``,
and loading a lean row via ``PlacementRecord.from_flat_dict`` requires an
explicit ``context: ComputationContext`` whose ``settings_hash()`` matches
``context_hash``; a partial ``ctx_*`` or ``initial_*`` set raises.
CSV ``to_flat_dict`` / ``from_flat_dict`` use a flat column layout.

.. autoclass:: metalsurfer.ml.schema.PlacementRecord
   :members:
   :undoc-members:

.. autoclass:: metalsurfer.ml.schema.ComputationContext
   :members:
   :undoc-members:

