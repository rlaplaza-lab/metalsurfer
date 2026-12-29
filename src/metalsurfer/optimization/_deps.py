"""Optional heavy dependencies (``torch`` / ``torch_sim``) for the optimization package.

This module is the single owner of the MLIP-stack imports so the rest of the
package keeps importing (and stays unit-testable) in environments without
torch/torch-sim installed -- e.g. ``from metalsurfer import AdsorptionConfig``
must work in CI.

Consumers access the symbols through the module object (``_deps.ts``,
``_deps.torch``, ...) instead of importing the names directly, so a single
``monkeypatch.setattr(_deps, "ts", stub)`` is visible everywhere.

This module must not import any other ``metalsurfer.optimization`` submodule.
"""

import logging
from typing import Any

from ..exceptions import DependencyMissingError

logger = logging.getLogger(__name__)


def missing_torch_sim(feature: str) -> DependencyMissingError:
    """Return a standardized error when ``torch-sim-atomistic`` is unavailable.

    Parameters
    ----------
    feature
        Name of the caller requiring ``torch-sim-atomistic``.
    """
    return DependencyMissingError(
        "torch-sim-atomistic",
        feature,
        "Install with: pip install torch-sim-atomistic>=0.8.0",
    )


try:
    import torch as _torch_mod
except ImportError:  # pragma: no cover - depends on the optional MLIP stack
    logger.debug("torch optional import unavailable", exc_info=True)
    torch: Any = None
else:  # pragma: no cover - depends on the optional MLIP stack
    torch = _torch_mod

ts: Any = None
ts_constraints: Any = None
InFlightAutoBatcher: Any = None
BinningAutoBatcher: Any = None
determine_max_batch_size: Any = None
calculate_memory_scalers: Any = None

try:  # pragma: no cover - requires the optional MLIP stack
    import torch_sim as _ts_mod
    import torch_sim.constraints as _ts_constraints_mod
    from torch_sim.autobatching import (
        BinningAutoBatcher as _BinningAutoBatcher,
    )
    from torch_sim.autobatching import (
        InFlightAutoBatcher as _InFlightAutoBatcher,
    )
    from torch_sim.autobatching import (
        calculate_memory_scalers as _calculate_memory_scalers,
    )
    from torch_sim.autobatching import (
        determine_max_batch_size as _determine_max_batch_size,
    )

    ts = _ts_mod
    ts_constraints = _ts_constraints_mod
    InFlightAutoBatcher = _InFlightAutoBatcher
    BinningAutoBatcher = _BinningAutoBatcher
    determine_max_batch_size = _determine_max_batch_size
    calculate_memory_scalers = _calculate_memory_scalers
except ImportError:
    logger.debug("torch-sim optional import unavailable", exc_info=True)


def require_fairchem_model(feature: str) -> Any:  # pragma: no cover
    """Import and return ``torch_sim.models.fairchem.FairChemModel``."""
    try:
        from torch_sim.models.fairchem import FairChemModel
    except ImportError as exc:
        raise DependencyMissingError(
            "fairchem",
            feature,
            "Install FairChem (e.g. pip install fairchem-core) and ensure "
            "torch-sim-atomistic>=0.8.0 is installed",
        ) from exc
    return FairChemModel


def import_d3_parameters_cls() -> Any:  # pragma: no cover
    """Import and return ``D3Parameters`` from nvalchemiops or torch-sim."""
    try:
        from nvalchemiops.torch.interactions.dispersion import D3Parameters
    except ImportError:
        from torch_sim.models.dispersion import D3Parameters
    return D3Parameters


def import_fairchem_d3_loader() -> Any:  # pragma: no cover
    """Return FairChem's ``_load_dftd3_parameters`` helper when available, else ``None``."""
    try:
        from fairchem.core.calculate.dftd3_calculator import _load_dftd3_parameters
    except ImportError:
        return None
    return _load_dftd3_parameters


def import_d3_sum_models() -> tuple[Any, Any]:  # pragma: no cover
    """Import and return ``(D3DispersionModel, SumModel)`` from torch-sim."""
    from torch_sim.models.dispersion import D3DispersionModel
    from torch_sim.models.interface import SumModel

    return D3DispersionModel, SumModel
