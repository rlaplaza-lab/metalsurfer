"""Substrate and material preparation for metalsurfer campaigns.

All helpers run **before** ``run_adsorption``, ``run_saturation``, or related
campaign APIs. Entry points validate substrates internally but never align,
resize, rewrite constraints, or re-equilibrate ionic positions.

:func:`prepare_substrate` **equilibrates substrate ionic positions by default**
(``slab_relaxation_mode="ionic_only"``) and attaches ASE ``FixAtoms`` for
adsorption via ``relax_top_layer`` / ``freeze_symbols`` prep kwargs (default:
entire substrate frozen). ``relax_top_layer=True`` is a material-aware shortcut
(simple height band on slabs; see
:func:`~metalsurfer.surface_prep.identify_relaxable_surface_indices`). Campaign
APIs read those ``FixAtoms`` only.

Typical flow: :func:`prepare_substrate` → optional
:func:`resize_substrate_for_molecule` after conformer generation → campaign API.

Step-by-step alternative: ``create_slab_from_*`` → ``substitute_alloy`` /
``deposit_adatoms`` → optional :func:`relax_substrate` → :func:`finalize_substrate`.

Prep-time substrate relaxation (``slab_relaxation_*``, TorchSim by default with
ASE fallback) is separate from placement relaxation (``fmax``,
``relaxation_steps``).
"""

from ._surfaces import (
    Substrate,
    apply_surface_constraints,
    create_slab_from_atoms,
    create_slab_from_bulk,
    deposit_adatoms,
    ensure_slab_z_alignment,
    substitute_alloy,
    validate_substrate,
    validate_substrate_conformer_sizing,
)
from .freeze import (
    check_frozen_substrate_displacement,
    compute_frozen_indices,
    frozen_indices_from_constraints,
    identify_relaxable_surface_indices,
    log_substrate_freeze_policy,
)
from .prep import (
    finalize_substrate,
    prepare_substrate,
    relax_substrate,
    resize_substrate_for_molecule,
)

__all__ = [
    "Substrate",
    "apply_surface_constraints",
    "check_frozen_substrate_displacement",
    "compute_frozen_indices",
    "create_slab_from_atoms",
    "create_slab_from_bulk",
    "deposit_adatoms",
    "ensure_slab_z_alignment",
    "finalize_substrate",
    "frozen_indices_from_constraints",
    "identify_relaxable_surface_indices",
    "log_substrate_freeze_policy",
    "prepare_substrate",
    "relax_substrate",
    "resize_substrate_for_molecule",
    "substitute_alloy",
    "validate_substrate",
    "validate_substrate_conformer_sizing",
]
