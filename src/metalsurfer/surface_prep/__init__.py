"""Substrate and material preparation for metalsurfer campaigns.

All helpers run **before** ``run_adsorption``, ``run_saturation``, or related
campaign APIs. Entry points validate substrates via
:func:`~metalsurfer.surface_prep.accept_substrate_for_api` but never align,
resize, rewrite constraints, or re-equilibrate ionic positions.

:func:`prepare_substrate` **equilibrates substrate ionic positions by default**
(``slab_relaxation_mode="ionic_only"``) and attaches ASE ``FixAtoms`` for
adsorption via ``relax_top_layer`` / ``freeze_symbols`` prep kwargs (default:
entire substrate frozen). ``relax_top_layer=True`` is a material-aware shortcut
(simple height band on slabs; see
:func:`~metalsurfer.surface_prep.identify_relaxable_surface_indices`). Campaign APIs read
those ``FixAtoms`` only.

Typical flow: :func:`prepare_substrate` → optional
:func:`resize_substrate_for_molecule` after conformer generation → campaign API.

Step-by-step alternative: ``create_slab_from_*`` → ``substitute_alloy`` /
``deposit_adatoms`` → optional :func:`relax_substrate` → :func:`finalize_substrate`.

Prep-time substrate relaxation (``slab_relaxation_*``, TorchSim by default with
ASE fallback) is separate from placement relaxation (``fmax``,
``relaxation_steps``).
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._surfaces import Substrate as Substrate
    from ._surfaces import accept_substrate_for_api as accept_substrate_for_api
    from ._surfaces import apply_surface_constraints as apply_surface_constraints
    from ._surfaces import (
        auto_resize_substrate_for_molecule as auto_resize_substrate_for_molecule,
    )
    from ._surfaces import coerce_substrate as coerce_substrate
    from ._surfaces import compute_minimum_supercell as compute_minimum_supercell
    from ._surfaces import create_slab_from_atoms as create_slab_from_atoms
    from ._surfaces import create_slab_from_bulk as create_slab_from_bulk
    from ._surfaces import deposit_adatoms as deposit_adatoms
    from ._surfaces import ensure_slab_z_alignment as ensure_slab_z_alignment
    from ._surfaces import substitute_alloy as substitute_alloy
    from ._surfaces import validate_substrate as validate_substrate
    from ._surfaces import (
        validate_substrate_conformer_sizing as validate_substrate_conformer_sizing,
    )
    from .freeze import (
        check_frozen_substrate_displacement as check_frozen_substrate_displacement,
    )
    from .freeze import compute_frozen_indices as compute_frozen_indices
    from .freeze import format_atom_index_ranges as format_atom_index_ranges
    from .freeze import (
        frozen_indices_from_constraints as frozen_indices_from_constraints,
    )
    from .freeze import (
        identify_relaxable_surface_indices as identify_relaxable_surface_indices,
    )
    from .freeze import log_substrate_freeze_policy as log_substrate_freeze_policy
    from .freeze import (
        max_frozen_substrate_displacement as max_frozen_substrate_displacement,
    )
    from .freeze import top_layer_indices_by_height as top_layer_indices_by_height
    from .prep import apply_material_pbc as apply_material_pbc
    from .prep import finalize_substrate as finalize_substrate
    from .prep import prepare_substrate as prepare_substrate
    from .prep import relax_substrate as relax_substrate
    from .prep import resize_substrate_for_molecule as resize_substrate_for_molecule

__all__ = [
    "Substrate",
    "accept_substrate_for_api",
    "apply_material_pbc",
    "apply_surface_constraints",
    "auto_resize_substrate_for_molecule",
    "check_frozen_substrate_displacement",
    "coerce_substrate",
    "compute_frozen_indices",
    "compute_minimum_supercell",
    "create_slab_from_atoms",
    "create_slab_from_bulk",
    "deposit_adatoms",
    "ensure_slab_z_alignment",
    "finalize_substrate",
    "format_atom_index_ranges",
    "frozen_indices_from_constraints",
    "identify_relaxable_surface_indices",
    "log_substrate_freeze_policy",
    "max_frozen_substrate_displacement",
    "prepare_substrate",
    "relax_substrate",
    "resize_substrate_for_molecule",
    "substitute_alloy",
    "top_layer_indices_by_height",
    "validate_substrate",
    "validate_substrate_conformer_sizing",
]

_LAZY_MODULES: dict[str, set[str]] = {
    "freeze": {
        "identify_relaxable_surface_indices",
        "top_layer_indices_by_height",
        "compute_frozen_indices",
        "frozen_indices_from_constraints",
        "max_frozen_substrate_displacement",
        "check_frozen_substrate_displacement",
        "format_atom_index_ranges",
        "log_substrate_freeze_policy",
    },
    "_surfaces": {
        "Substrate",
        "accept_substrate_for_api",
        "apply_surface_constraints",
        "auto_resize_substrate_for_molecule",
        "coerce_substrate",
        "compute_minimum_supercell",
        "create_slab_from_atoms",
        "create_slab_from_bulk",
        "deposit_adatoms",
        "ensure_slab_z_alignment",
        "substitute_alloy",
        "validate_substrate",
        "validate_substrate_conformer_sizing",
    },
    "prep": {
        "apply_material_pbc",
        "finalize_substrate",
        "prepare_substrate",
        "relax_substrate",
        "resize_substrate_for_molecule",
    },
}


_NAME_TO_MODULE = {n: m for m, names in _LAZY_MODULES.items() for n in names}


def __getattr__(name: str) -> Any:
    mod = _NAME_TO_MODULE.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{mod}", __name__), name)


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
