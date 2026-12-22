"""TorchSim 0.7+ batched relaxations and ASE-compatible single-point wrapper.

Package layout (all public symbols are re-exported here):

``_deps``
    Sole owner of optional ``torch`` and ``torch_sim`` imports.
``_model``
    FairChem/UMA model setup, device/PBC helpers, and :class:`TorchSimCalculator`.
``_optimize``
    Native ``ts.optimize`` batched relaxations, ``ts.static`` batched single
    points, and thread-safe ``(model_id, device, padding)`` memory-scaler caching.
"""

from ._model import TorchSimCalculator, setup_single_model, setup_torchsim_model
from ._optimize import (
    ParallelCapacity,
    batch_static,
    clear_autobatcher_cache,
    estimate_parallel_relaxation_capacity,
    optimize_adsorbate_slab_batched,
    optimize_isolated_molecules_batched,
    relax_structures_batched,
)

__all__ = [
    "ParallelCapacity",
    "TorchSimCalculator",
    "batch_static",
    "clear_autobatcher_cache",
    "estimate_parallel_relaxation_capacity",
    "optimize_adsorbate_slab_batched",
    "optimize_isolated_molecules_batched",
    "relax_structures_batched",
    "setup_single_model",
    "setup_torchsim_model",
]
