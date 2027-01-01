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

.. autoclass:: metalsurfer.models.PlacementPose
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
joint-tuplet outcomes live in ``metalsurfer.reporting``.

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

:class:`~metalsurfer.ml.schema.ComputationContext` captures the model,
convergence, and placement settings hashed into ``context_hash`` on CSV exports
(schema version **4.0**).

.. autoclass:: metalsurfer.ml.schema.ComputationContext
   :members:
   :undoc-members:

