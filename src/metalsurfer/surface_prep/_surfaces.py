"""Slab construction (bulk + Miller), alloy substitution, adatoms, and ``Substrate``."""

import copy
import logging
import math
import os
import sys
import threading
import types
from collections.abc import Sequence
from typing import Any, NoReturn

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.filters import UnitCellFilter
from ase.optimize import BFGS, FIRE, LBFGS
from scipy.spatial.distance import pdist

from .._geom_pbc import (
    minimum_image_cartesian_delta,
    reciprocal_plane_spacings,
    slab_normal,
)
from .._numeric_defaults import (
    CELL_C_PERP_TOL_ANG,
    DEFAULT_ADATOM_ADSORPTION_HEIGHT_ANG,
    DEFAULT_BOTTOM_ANCHOR_MAX_OFFSET_ANG,
    DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    DEFAULT_SLAB_TOP_VACUUM_ANG,
    DEFAULT_SUBSTRATE_N_VARIANTS,
    DEFAULT_TOP_LAYER_TOLERANCE,
    MIN_CALCULATOR_CELL_C_ANG,
    MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
    MIN_VALIDATED_SLAB_VACUUM_FRACTION,
    SLAB_VACUUM_FACE_MARGIN_ANG,
    SURFACE_CELL_GEOM_DET_EPS,
)
from .._utils import CELL_DET_EPS, cell_has_volume
from ..config import (
    SLAB_RELAXATION_MODE,
    SLAB_RELAXATION_OPTIMIZER,
    AdsorptionConfig,
    _check_in_range,
    _check_non_negative,
    _check_positive,
    _check_positive_int,
    _validate_relaxation_settings,
    validate_site_generator_for_material,
)
from ..exceptions import (
    DependencyMissingError,
    GeometryValidationError,
    OptimizationError,
)
from ..io_results import _write_clean_xyz, _write_poscar_if_valid
from ..placement._material import (
    material_aware_pbc,
    prepare_atoms_for_calculator,
    require_atoms_pbc_matches_material,
    validate_material_type,
)
from ..placement.geometry import _get_covalent_radius, unit_normal
from ..placement.site_enumeration import get_hollow_sites_for_adatoms
from .freeze import (
    compute_frozen_indices,
    frozen_indices_from_constraints,
    identify_relaxable_surface_indices,
)

logger = logging.getLogger(__name__)

_VARIANT_DEDUP_MAX_ATTEMPTS: int = 8
_CELL_C_TILT_COLLINEAR_TOL_ANG: float = 1e-6


def _fractional_spans(atoms: Atoms) -> np.ndarray:
    """Return fractional coordinate span along each lattice vector."""
    frac = atoms.get_scaled_positions(wrap=False)
    return np.max(frac, axis=0) - np.min(frac, axis=0)


def _vacuum_margins_ang(atoms: Atoms) -> np.ndarray:
    """Vacuum margin (Å) along each lattice plane normal from fractional spans."""
    cell = np.asarray(atoms.get_cell(), dtype=float)
    return reciprocal_plane_spacings(cell) * (1.0 - _fractional_spans(atoms))


def _dependency_error_for_slab_import(exc: ImportError) -> DependencyMissingError:
    """Map a failed ``fairchem.data.oc`` import to an actionable :class:`DependencyMissingError`."""
    cur: BaseException | None = exc
    while cur is not None:
        if (
            isinstance(cur, ModuleNotFoundError) and cur.name == "pkg_resources"
        ) or "pkg_resources" in str(cur):
            return DependencyMissingError(
                "setuptools",
                "create_slab_from_bulk",
                "Install with: pip install 'setuptools>=65,<81' "
                "(setuptools 81+ removed pkg_resources)",
            )
        cur = cur.__cause__
    show_underlying = (
        not isinstance(exc, ModuleNotFoundError) or "fairchem" not in str(exc).lower()
    )
    extra = f". Underlying error: {exc!s}" if show_underlying else ""
    return DependencyMissingError(
        "fairchem-data-oc",
        "create_slab_from_bulk",
        f"Install with: pip install fairchem-data-oc{extra}",
    )


_FAIRCHEM_IMPORT_LOCK = threading.Lock()


def _import_fairchem_bulk_slab() -> tuple[Any, Any]:
    """Import ``(Bulk, Slab)`` from ``fairchem.data.oc.core``.

    Bridges the ``fairchem-core>=2.27`` relocation of ``download_large_files``
    from ``fairchem.core.scripts`` to ``fairchem.core.common`` while
    ``fairchem-data-oc==1.0.2`` still imports the legacy path. Self-retires
    once ``fairchem-data-oc`` imports the new path directly.
    """
    try:
        from fairchem.data.oc.core import Bulk, Slab
    except ImportError as exc:
        if "download_large_files" not in str(exc):
            raise _dependency_error_for_slab_import(exc) from exc
        with _FAIRCHEM_IMPORT_LOCK:
            try:
                import fairchem.core as fc_core
                import fairchem.core.common.download_large_files as dlf
            except ImportError:
                raise _dependency_error_for_slab_import(exc) from exc
            try:
                import fairchem.core.scripts as fc_scripts
            except ModuleNotFoundError:
                fc_scripts = types.ModuleType("fairchem.core.scripts")
                fc_scripts.__path__ = []
                fc_scripts = sys.modules.setdefault("fairchem.core.scripts", fc_scripts)
            if not hasattr(fc_scripts, "__path__"):
                fc_scripts.__path__ = []
            if not hasattr(fc_core, "scripts"):
                fc_core.scripts = fc_scripts
            dlf_mod = sys.modules.setdefault(
                "fairchem.core.scripts.download_large_files", dlf
            )
            if not hasattr(fc_scripts, "download_large_files"):
                fc_scripts.download_large_files = dlf_mod
            try:
                from fairchem.data.oc.core import Bulk, Slab
            except ImportError as retry_exc:
                raise _dependency_error_for_slab_import(retry_exc) from retry_exc
    return Bulk, Slab


class Substrate:
    """Campaign handle for a slab, nanoparticle, or porous framework.

    Access the ASE structure via ``substrate.atoms``. ``material_type`` is
    required. ``finalized`` is set by
    :func:`~metalsurfer.surface_prep.finalize_substrate` after validation so
    campaign entry points can skip repeating that work.
    """

    def __init__(
        self,
        atoms: Atoms,
        *,
        material_type: str,
        finalized: bool = False,
    ):
        self.atoms = atoms
        self.material_type = validate_material_type(material_type)
        self.finalized = finalized


def ensure_slab_z_alignment(
    atoms: Atoms,
    *,
    min_top_vacuum: float = DEFAULT_SLAB_TOP_VACUUM_ANG,
    min_cell_c: float = MIN_CALCULATOR_CELL_C_ANG,
) -> Atoms:
    """Bottom-anchor a slab and ensure vacuum above the top surface layer.

    Returns a copy of *atoms* shifted so ``min(z) == 0`` and with the c-vector
    extended to at least ``max(z_max + min_top_vacuum, min_cell_c)``.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    min_top_vacuum
        Minimum vacuum height above the top surface layer in Å.
    min_cell_c
        Minimum c-vector length in Å.
    """
    if len(atoms) == 0:
        raise GeometryValidationError("Substrate has no atoms")
    aligned = atoms.copy()
    pos = aligned.get_positions()
    if not np.all(np.isfinite(pos)):
        raise GeometryValidationError("Substrate contains non-finite atomic positions")
    cell = np.array(aligned.get_cell(), dtype=float)
    n_hat = slab_normal(cell)
    c_proj = float(np.dot(cell[2], n_hat))
    c_perp = abs(c_proj)
    heights = pos @ n_hat
    h_min = float(np.min(heights))
    h_max = float(np.max(heights))

    if c_perp > 0.0:
        if c_proj >= 0.0:
            vacuum_below = h_min
            vacuum_above = c_perp - h_max
        else:
            vacuum_below = -h_max
            vacuum_above = c_perp + h_min
        if vacuum_below > vacuum_above + SLAB_VACUUM_FACE_MARGIN_ANG:
            logger.warning(
                "Slab has more vacuum below the substrate (%.1f A) than above "
                "(%.1f A); re-aligning to bottom-anchored layout with vacuum "
                "above max(z)",
                vacuum_below,
                vacuum_above,
            )

    cell_changed = False
    if c_proj < -CELL_DET_EPS:
        cell[2] = -cell[2]
        c_proj = -c_proj
        cell_changed = True

    if abs(h_min) > DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS:
        pos = pos.copy() - h_min * n_hat
        # FairChem slabs may carry FixAtoms; bypass so the whole slab shifts.
        aligned.set_positions(pos, apply_constraint=False)
        h_max -= h_min

    target_c = max(min_cell_c, h_max + min_top_vacuum)
    if c_perp < target_c:
        if (
            c_perp <= CELL_DET_EPS
            or float(np.linalg.norm(cell[2] - c_proj * n_hat))
            < _CELL_C_TILT_COLLINEAR_TOL_ANG
        ):
            cell[2] = target_c * n_hat
        else:
            cell[2] = cell[2] * (target_c / c_perp)
        cell_changed = True

    if cell_changed:
        aligned.set_cell(cell)

    return aligned


def apply_surface_constraints(
    atoms: Atoms,
    *,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    material_type: str,
    pore_threshold: float | None = None,
) -> Atoms:
    """Attach ASE ``FixAtoms`` to *atoms* according to the surface freeze policy.

    Call during substrate preparation **before** passing the structure to
    campaign API entry points. Placement relaxation reads these constraints via
    ``frozen_indices_from_constraints`` only.

    Default ``relax_top_layer=False`` freezes every substrate atom. Set
    ``relax_top_layer=True`` for a material-aware shortcut that leaves the
    exposed surface free (see :func:`~metalsurfer.surface_prep.identify_relaxable_surface_indices`;
    requires the correct *material_type*). For full control,
    attach custom ASE constraints to *atoms* yourself and skip this helper.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    relax_top_layer
        Whether to leave the top surface layer free.
    freeze_symbols
        Symbols to freeze regardless of layer.
    top_layer_tolerance
        Height tolerance for identifying the top layer in Å.
    material_type
        Material type string (e.g. "slab", "porous", "nanoparticle").
    pore_threshold
        Optional pore threshold in Å for porous materials.
    """
    result = atoms.copy()
    frozen = compute_frozen_indices(
        result,
        relax_top_layer=relax_top_layer,
        freeze_symbols=freeze_symbols,
        top_layer_tolerance=top_layer_tolerance,
        material_type=material_type,
        pore_threshold=pore_threshold,
    )
    if relax_top_layer and not frozen and len(result) > 0:
        logger.warning(
            "relax_top_layer=True left no atoms frozen (tolerance=%.3f A, "
            "material_type=%s); freezing entire substrate instead",
            top_layer_tolerance,
            material_type,
        )
        frozen = list(range(len(result)))
    result.set_constraint(FixAtoms(indices=frozen))
    return result


def coerce_substrate(
    substrate: Substrate | Atoms,
    *,
    material_type: str | None = None,
    copy: bool = False,
) -> Substrate:
    """Normalize input to :class:`Substrate` without changing geometry.

    - Already a :class:`Substrate`: returned as-is unless ``copy=True``
      (preserves ``finalized``; a passed *material_type* must match).
    - Plain ``Atoms``: *material_type* required; atoms are always copied.

    Geometry alignment, sizing, and constraints must be applied via the prep
    helpers before calling campaign APIs.

    Parameters
    ----------
    substrate
        Substrate or ASE Atoms.
    material_type
        Required for bare Atoms; must match an existing Substrate.
    copy
        Copy a Substrate's atoms. Bare Atoms are always copied.
    """
    if isinstance(substrate, Substrate):
        if material_type is not None and material_type != substrate.material_type:
            raise ValueError(
                f"material_type {material_type!r} does not match substrate "
                f"material_type {substrate.material_type!r}"
            )
        if not copy:
            return substrate
        return Substrate(
            substrate.atoms.copy(),
            material_type=substrate.material_type,
            finalized=substrate.finalized,
        )
    if isinstance(substrate, Atoms):
        if material_type is None:
            raise ValueError(
                "material_type is required when wrapping ase.Atoms "
                "('slab', 'nanoparticle', or 'porous')"
            )
        return Substrate(substrate.copy(), material_type=material_type)
    raise TypeError(
        f"substrate must be a Substrate or ase.Atoms, got {type(substrate).__name__}"
    )


def _warn_missing_fixatoms(slab: Atoms) -> None:
    if frozen_indices_from_constraints(slab):
        return
    logger.warning(
        "Substrate has no FixAtoms constraints; all %d substrate atoms will "
        "relax during adsorption. Call apply_surface_constraints during "
        "substrate preparation to freeze atoms",
        len(slab),
    )


def _validate_nanoparticle_box_margin(atoms: Atoms, config: AdsorptionConfig) -> None:
    """Ensure a non-empty nanoparticle box has sufficient vacuum margins."""
    cell = np.asarray(atoms.get_cell(), dtype=float)
    if not cell_has_volume(cell):
        return
    min_margin = float(np.min(_vacuum_margins_ang(atoms)))
    if min_margin < config.min_pbc_image_separation:
        raise GeometryValidationError(
            f"Nanoparticle simulation cell is too tight "
            f"(minimum vacuum margin {min_margin:.1f} A along a lattice "
            f"direction; need at least {config.min_pbc_image_separation:.1f} A). "
            "Build a larger orthorhombic cell around the cluster before "
            "calling campaign APIs."
        )


def validate_substrate(
    substrate: Atoms,
    *,
    material_type: str,
    config: AdsorptionConfig,
    conformers: list[Atoms] | None = None,
    require_bottom_anchor: bool = True,
) -> None:
    """Validate that *substrate* is ready for campaign API entry points.

    Raises :class:`~metalsurfer.exceptions.GeometryValidationError` when the
    substrate is misaligned, undersized, or incompatible with *material_type*.

    When *conformers* is provided, also checks in-plane image separation
    (prefer calling :func:`validate_substrate_conformer_sizing` from screening
    prep after resize instead of bundling it here).

    Parameters
    ----------
    substrate
        ASE Atoms substrate.
    material_type
        Material type string (e.g. "slab", "porous", "nanoparticle").
    config
        Adsorption configuration.
    conformers
        Optional conformer list for image-separation checks.
    require_bottom_anchor
        Whether to enforce bottom-anchored geometry.
    """
    pos = substrate.get_positions()
    if len(pos) == 0:
        raise GeometryValidationError("Substrate has no atoms")
    if not np.all(np.isfinite(pos)):
        raise GeometryValidationError("Substrate contains non-finite atomic positions")

    cell = np.array(substrate.get_cell(), dtype=float)
    n_hat = slab_normal(cell)
    heights = pos @ n_hat
    h_min = float(np.min(heights))
    h_max = float(np.max(heights))
    if (
        material_type == "slab"
        and require_bottom_anchor
        and abs(h_min) > DEFAULT_BOTTOM_ANCHOR_MAX_OFFSET_ANG
    ):
        raise GeometryValidationError(
            f"Substrate is not bottom-anchored (min(h)={h_min:.3f} A; expected ~0). "
            "Call ensure_slab_z_alignment during substrate preparation."
        )

    require_atoms_pbc_matches_material(substrate, material_type, context="Substrate")

    if material_type in ("slab", "porous") and not cell_has_volume(
        cell, eps=SURFACE_CELL_GEOM_DET_EPS
    ):
        cell_det = (
            float(np.linalg.det(cell))
            if cell.shape == (3, 3) and np.all(np.isfinite(cell))
            else 0.0
        )
        raise GeometryValidationError(
            f"Substrate cell is degenerate (det={cell_det:.2e}). "
            "Provide a non-zero periodic cell during preparation."
        )

    c_proj = float(np.dot(cell[2], n_hat))
    c_perp = abs(c_proj)

    if material_type == "slab":
        a_len = float(np.linalg.norm(cell[0]))
        b_len = float(np.linalg.norm(cell[1]))
        ab_area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        if (
            a_len <= SURFACE_CELL_GEOM_DET_EPS
            or b_len <= SURFACE_CELL_GEOM_DET_EPS
            or ab_area <= SURFACE_CELL_GEOM_DET_EPS
        ):
            raise GeometryValidationError(
                f"Slab in-plane lattice vectors must be positive and non-collinear "
                f"(a={a_len:.3f} A, b={b_len:.3f} A)."
            )
        if c_perp <= SURFACE_CELL_GEOM_DET_EPS:
            raise GeometryValidationError(
                "Slab cell c-vector perpendicular height must be positive"
            )
        if require_bottom_anchor and c_proj <= 0.0:
            raise GeometryValidationError(
                "Slab cell c-vector must project positively along slab_normal "
                "when bottom-anchored."
            )
        total_vacuum = c_perp - (h_max - h_min)
        if (
            total_vacuum
            < DEFAULT_SLAB_TOP_VACUUM_ANG * MIN_VALIDATED_SLAB_VACUUM_FRACTION
        ):
            vacuum_desc = (
                "vacuum above the top surface layer"
                if require_bottom_anchor
                else "total slab vacuum"
            )
            raise GeometryValidationError(
                f"Insufficient {vacuum_desc} "
                f"({total_vacuum:.1f} A along slab normal). "
                f"Call ensure_slab_z_alignment with at least "
                f"{DEFAULT_SLAB_TOP_VACUUM_ANG:.0f} A top vacuum."
            )
        if c_perp + CELL_C_PERP_TOL_ANG < MIN_CALCULATOR_CELL_C_ANG:
            raise GeometryValidationError(
                f"Slab perpendicular c-spacing ({c_perp:.1f} A) is below the minimum "
                f"{MIN_CALCULATOR_CELL_C_ANG:.0f} A required by the calculator. "
                "Extend vacuum via ensure_slab_z_alignment during preparation."
            )

    if (
        material_type == "porous"
        and c_perp + CELL_C_PERP_TOL_ANG < MIN_CALCULATOR_CELL_C_ANG
    ):
        raise GeometryValidationError(
            f"Porous perpendicular c-spacing ({c_perp:.1f} A) is below the minimum "
            f"{MIN_CALCULATOR_CELL_C_ANG:.0f} A required by the calculator."
        )

    if material_type == "nanoparticle":
        _validate_nanoparticle_box_margin(substrate, config)

    _warn_missing_fixatoms(substrate)

    if conformers and material_type != "nanoparticle":
        validate_substrate_conformer_sizing(
            substrate,
            conformers=conformers,
            config=config,
            material_type=material_type,
        )


def validate_substrate_conformer_sizing(
    substrate: Atoms | Substrate,
    *,
    conformers: list[Atoms],
    config: AdsorptionConfig,
    material_type: str | None = None,
) -> None:
    """Ensure periodic image separation or cluster box padding fits *conformers*.

    Parameters
    ----------
    substrate
        ASE Atoms or :class:`Substrate`.
    conformers
        List of conformer ASE Atoms.
    config
        Adsorption configuration.
    material_type
        Material type string; required for bare ``Atoms``, must match an
        existing :class:`Substrate`.
    """
    container = coerce_substrate(substrate, material_type=material_type)
    atoms, resolved_material = container.atoms, container.material_type
    cell = np.array(atoms.get_cell(), dtype=float)

    if resolved_material == "nanoparticle":
        _validate_nanoparticle_box_margin(atoms, config)
        return

    diameter = _molecule_diameter(conformers)
    if resolved_material == "porous":
        nx, ny, nz = _compute_minimum_supercell_3d(
            cell,
            diameter,
            config.min_pbc_image_separation,
        )
        if nx > 1 or ny > 1 or nz > 1:
            raise GeometryValidationError(
                f"Periodic image separation is too small for adsorbate "
                f"diameter {diameter:.1f} A (needs repeat at least ({nx}, {ny}, {nz})). "
                "Call auto_resize_substrate_for_molecule during substrate preparation."
            )
        return

    nx, ny = compute_minimum_supercell(
        cell,
        diameter,
        config.min_pbc_image_separation,
    )
    if nx > 1 or ny > 1:
        raise GeometryValidationError(
            f"In-plane periodic image separation is too small for adsorbate "
            f"diameter {diameter:.1f} A (needs repeat at least ({nx}, {ny}, 1)). "
            "Call auto_resize_substrate_for_molecule during substrate preparation."
        )


def _check_api_substrate_invariants(slab: Atoms) -> None:
    """Lightweight campaign-entry checks (constraints present / FixAtoms type)."""
    if len(slab) == 0:
        raise GeometryValidationError("Substrate has no atoms")
    _warn_missing_fixatoms(slab)


def accept_substrate_for_api(
    slab: Substrate,
    *,
    config: AdsorptionConfig,
) -> Substrate:
    """Return a substrate ready for campaign APIs.

    When *slab* is already finalized (from
    :func:`~metalsurfer.surface_prep.finalize_substrate`), only API invariants
    are checked — full vacuum/cell validation is not repeated. A non-finalized
    :class:`Substrate` still runs :func:`validate_substrate`. Bare ``Atoms``
    are rejected.

    Parameters
    ----------
    slab
        Prepared :class:`Substrate`.
    config
        Adsorption configuration.
    """
    if not isinstance(slab, Substrate):
        raise TypeError(
            "pass metalsurfer.surface_prep.Substrate(..., material_type=...) "
            "or prepare_substrate; "
            f"got {type(slab).__name__}"
        )
    validate_site_generator_for_material(config.site_generator, slab.material_type)
    if slab.finalized:
        _check_api_substrate_invariants(slab.atoms)
    else:
        validate_substrate(
            slab.atoms,
            material_type=slab.material_type,
            config=config,
            conformers=None,
            require_bottom_anchor=False,
        )
    return slab


# ---------------------------------------------------------------------------
# Base slab creation
# ---------------------------------------------------------------------------


def create_slab_from_bulk(
    bulk_id: str,
    miller_indices: Sequence[int] = (0, 0, 1),
    supercell: Sequence[int] = (2, 2, 1),
    results_dir: str = "results",
    calculator=None,
    *,
    material_type: str,
    config: AdsorptionConfig,
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
) -> Substrate:
    """Create a surface slab from a Materials Project bulk entry.

    Applies :func:`ensure_slab_z_alignment`.

    Parameters
    ----------
    bulk_id:
        Materials Project ID (e.g. ``"mp-33"`` for Ru).
    miller_indices:
        3-index Miller notation for the desired surface.
    supercell:
        Repeat factors applied after slab generation.
    results_dir:
        Directory where reference POSCAR / XYZ files are saved.
    calculator:
        Optional calculator used when slab relaxation is requested.
    material_type:
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    config:
        Adsorption configuration.
    relaxation_mode:
        One of ``"none"``, ``"ionic_only"``, ``"cell_only"``, or ``"full"``.
    relaxation_optimizer:
        One of ``"lbfgs"``, ``"bfgs"``, or ``"fire"``.
    relaxation_fmax:
        Force convergence threshold for slab relaxation.
    relaxation_steps:
        Maximum optimisation steps for slab relaxation.
    """
    validate_material_type(material_type)
    if (
        not isinstance(miller_indices, (tuple, list))
        or len(miller_indices) != 3
        or any(
            isinstance(x, bool) or not isinstance(x, (int, np.integer))
            for x in miller_indices
        )
    ):
        raise ValueError(
            f"miller_indices must be a 3-integer sequence, got {miller_indices!r}"
        )
    miller_tuple: tuple[int, int, int] = (
        int(miller_indices[0]),
        int(miller_indices[1]),
        int(miller_indices[2]),
    )
    if not any(miller_tuple):
        raise ValueError("miller_indices cannot be all zeros (0, 0, 0)")
    if (
        not isinstance(supercell, (tuple, list))
        or len(supercell) != 3
        or any(
            isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < 1
            for x in supercell
        )
    ):
        raise ValueError(f"supercell must be 3 positive integers, got {supercell!r}")
    supercell_tuple: tuple[int, int, int] = (
        int(supercell[0]),
        int(supercell[1]),
        int(supercell[2]),
    )
    if material_type == "slab" and supercell_tuple[2] != 1:
        raise GeometryValidationError(
            f"supercell[2] must be 1 for material_type='slab' (got {supercell_tuple!r}); "
            "repeating a slab along c stacks multiple slabs across vacuum."
        )

    mode, opt_name, fmax, steps = _resolve_slab_relaxation_settings(
        config,
        relaxation_mode=relaxation_mode,
        relaxation_optimizer=relaxation_optimizer,
        relaxation_fmax=relaxation_fmax,
        relaxation_steps=relaxation_steps,
    )

    Bulk, Slab = _import_fairchem_bulk_slab()
    if mode != "none" and calculator is None:
        raise ValueError(
            f"Slab relaxation mode {mode!r} requires a calculator "
            "(pass calculator=... or relaxation_mode='none')."
        )

    logger.info(
        "Creating slab from %s, Miller %s, supercell %s",
        bulk_id,
        miller_tuple,
        supercell_tuple,
    )

    bulk = Bulk(bulk_src_id_from_db=bulk_id)
    if bulk.src_id != bulk_id:
        # FairChem falls back to a RANDOM bulk (warning only) when the src id
        # is missing from its database; fail loudly instead of silently
        # building a slab from the wrong material.
        raise GeometryValidationError(
            f"bulk_id={bulk_id!r} was not found in the FairChem bulk database "
            "(OC20/OC25 bulks; many oxides are absent). Build the substrate "
            "with ASE and pass it via slab= to prepare_substrate instead."
        )
    slabs = Slab.from_bulk_get_specific_millers(
        bulk=bulk, specific_millers=miller_tuple
    )
    if not slabs:
        raise GeometryValidationError(
            "No slabs were generated for bulk_id="
            f"{bulk_id!r}, miller_indices={miller_tuple!r}. "
            "Try a different Miller index, bulk source, or supercell."
        )
    if len(slabs) > 1:
        logger.info(
            "FairChem returned %d slab terminations for %s Miller %s; "
            "selecting termination 0",
            len(slabs),
            bulk_id,
            miller_tuple,
        )
    slab = slabs[0]

    logger.info(
        "Original slab: %d atoms, cell: %s",
        len(slab.atoms),
        slab.atoms.cell.lengths(),
    )
    slab.atoms = slab.atoms.repeat(supercell_tuple)
    logger.info(
        "Expanded slab: %d atoms, cell: %s",
        len(slab.atoms),
        slab.atoms.cell.lengths(),
    )
    if material_type == "slab":
        slab.atoms = ensure_slab_z_alignment(slab.atoms)
    slab.atoms.set_pbc(material_aware_pbc(material_type))
    # Clear FairChem's auto-attached partial FixAtoms before clean-slab
    # relaxation so bulk-cleavage constraints do not distort relaxation or
    # leak into downstream finalize_substrate freeze policies.
    slab.atoms.set_constraint()

    if mode != "none":
        logger.info(
            "Relaxing clean slab with mode=%s, optimizer=%s, fmax=%.4f, steps=%d",
            mode,
            opt_name,
            fmax,
            steps,
        )
        slab.atoms = _relax_slab_structure(
            slab.atoms,
            calculator,
            mode=mode,
            optimizer_name=opt_name,
            fmax=fmax,
            steps=steps,
            config=config,
            context="create_slab_from_bulk",
        )

    if material_type == "slab":
        slab.atoms = ensure_slab_z_alignment(slab.atoms)
    slab.atoms.set_pbc(material_aware_pbc(material_type))

    _save_reference_slab_artifacts(
        slab.atoms,
        results_dir=results_dir,
        stem="clean_slab",
        write_vasp=config.write_vasp_inputs,
    )
    logger.info("Saved clean slab reference files to %s", results_dir)

    return Substrate(slab.atoms, material_type=material_type)


def create_slab_from_atoms(
    atoms: Atoms,
    *,
    material_type: str,
    align: bool = True,
) -> Substrate:
    """Wrap an existing ASE ``Atoms`` object into a :class:`Substrate`.

    Sets geometric PBC for *material_type* (ASE builders often leave slabs as
    ``[T,T,T]``). When *material_type* is ``"slab"`` and *align* is true, also
    applies :func:`ensure_slab_z_alignment`. Pass ``align=False`` for
    pre-aligned DFT or experimental structures.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    material_type
        Material type string.
    align
        Whether to apply z-alignment for slabs.
    """
    container = coerce_substrate(atoms, material_type=material_type)
    if material_type == "slab" and align:
        container.atoms = ensure_slab_z_alignment(container.atoms)
    container.atoms.set_pbc(material_aware_pbc(material_type))
    return container


# ---------------------------------------------------------------------------
# Alloy substitution
# ---------------------------------------------------------------------------


def _consider_variant(
    candidate: Atoms,
    *,
    calculator,
    best_energy: float,
    best_atoms: Atoms | None,
    context: str,
    keep_last_without_calculator: bool = False,
) -> tuple[float, Atoms | None, BaseException | None]:
    """Update best variant when *candidate* is better (or first without calculator)."""
    if calculator is None:
        # No energy ranking available. By default keep the first sampled variant;
        # ``deposit_adatoms`` opts into last-wins across variants.
        if best_atoms is None or keep_last_without_calculator:
            return best_energy, candidate.copy(), None
        return best_energy, best_atoms, None
    try:
        work = prepare_atoms_for_calculator(
            candidate,
            context=context or "Variant",
        )
        work.calc = calculator
        energy = float(work.get_potential_energy())
        if not math.isfinite(energy):
            if context:
                logger.warning("%s failed: non-finite energy %s", context, energy)
            return best_energy, best_atoms, ValueError(f"non-finite energy {energy}")
        if energy < best_energy:
            return energy, candidate.copy(), None
    except (OptimizationError, DependencyMissingError, GeometryValidationError):
        raise
    except (RuntimeError, ValueError) as exc:
        if context:
            logger.warning("%s failed: %s", context, exc)
        return best_energy, best_atoms, exc
    return best_energy, best_atoms, None


def _save_reference_slab_artifacts(
    atoms: Atoms,
    *,
    results_dir: str,
    stem: str,
    write_vasp: bool,
) -> None:
    """Write ``{stem}.xyz`` and optional VASP POSCAR under *results_dir*."""
    os.makedirs(results_dir, exist_ok=True)
    _write_clean_xyz(atoms, f"{results_dir}/{stem}.xyz")
    if write_vasp:
        _write_poscar_if_valid(
            atoms,
            f"{results_dir}/{stem}_POSCAR",
            label=stem,
        )


def _resolve_slab_relaxation_settings(
    config: AdsorptionConfig,
    *,
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
) -> tuple[SLAB_RELAXATION_MODE, SLAB_RELAXATION_OPTIMIZER, float, int]:
    """Resolve per-call slab relaxation settings with config fallbacks."""
    mode = (
        relaxation_mode if relaxation_mode is not None else config.slab_relaxation_mode
    )
    opt = (
        relaxation_optimizer
        if relaxation_optimizer is not None
        else config.slab_relaxation_optimizer
    )
    fmax = (
        relaxation_fmax
        if relaxation_fmax is not None
        else (
            config.slab_relaxation_fmax
            if config.slab_relaxation_fmax is not None
            else config.fmax
        )
    )
    steps = (
        relaxation_steps
        if relaxation_steps is not None
        else config.slab_relaxation_steps
    )
    _validate_relaxation_settings(mode, opt, fmax, steps, prefix="relaxation_")
    return mode, opt, float(fmax), int(steps)


def _has_valid_cached_energy(
    atoms: Atoms, *, allow_slab_pbc_flip: bool = False
) -> bool:
    """Return True when *atoms* already carries a valid finite cached calculator energy."""
    calc = atoms.calc
    if calc is None or not callable(getattr(calc, "check_state", None)):
        return False
    results = getattr(calc, "results", {})
    if "energy" not in results:
        return False
    try:
        energy = float(results["energy"])
    except (TypeError, ValueError):
        return False
    if not math.isfinite(energy):
        return False
    changes = calc.check_state(atoms)
    if not changes:
        return True
    if allow_slab_pbc_flip and list(changes) == ["pbc"]:
        calc_atoms = getattr(calc, "atoms", None)
        if calc_atoms is not None:
            pair = {
                tuple(bool(x) for x in atoms.get_pbc()),
                tuple(bool(x) for x in calc_atoms.get_pbc()),
            }
            return pair == {(True, True, True), (True, True, False)}
    return False


def _can_relax_with_torchsim(
    atoms_list: Sequence[Atoms],
    calculator: object,
    *,
    mode: SLAB_RELAXATION_MODE,
) -> bool:
    """Return whether *atoms_list* can be relaxed natively via TorchSim ``ts.optimize``."""
    if mode == "none" or not atoms_list or getattr(calculator, "_model", None) is None:
        return False
    # Lazy import so importing surface_prep never pulls torch when unused.
    from ..optimization import TorchSimCalculator

    if not isinstance(calculator, TorchSimCalculator):
        return False
    if any(not isinstance(c, FixAtoms) for at in atoms_list for c in at.constraints):
        return False
    if mode == "ionic_only":
        return True
    if mode in ("cell_only", "full"):
        return all(
            [bool(x) for x in at.get_pbc()] == [True, True, True] for at in atoms_list
        )
    return False


def _ensure_stress_calculator(
    calculator: Any,
    *,
    mode: SLAB_RELAXATION_MODE,
    config: AdsorptionConfig | None,
) -> Any:
    """Upgrade a non-stress ``TorchSimCalculator`` when *mode* relaxes the cell."""
    if (
        mode in ("cell_only", "full")
        and calculator is not None
        and getattr(calculator, "_compute_stress", True) is False
    ):
        from .. import optimization

        if (
            isinstance(calculator, optimization.TorchSimCalculator)
            and calculator._model_name is not None
            and calculator._task_name is not None
        ):
            device = calculator._device or (
                config.device if config is not None else "cpu"
            )
            calculator, _ = optimization.setup_single_model(
                calculator._model_name,
                device,
                task_name=calculator._task_name,
                dispersion=calculator._dispersion,
                compute_stress=True,
            )
    return calculator


def _relax_structures_with_torchsim(
    atoms_list: Sequence[Atoms],
    calculator: object,
    *,
    mode: SLAB_RELAXATION_MODE,
    optimizer_name: SLAB_RELAXATION_OPTIMIZER,
    fmax: float,
    steps: int,
    config: AdsorptionConfig | None = None,
    context: str = "slab",
) -> list[Atoms | None]:
    """Batch-relax *atoms_list* via TorchSim, restoring caller PBC and constraints."""
    from ..optimization import TorchSimCalculator
    from ..optimization._optimize import relax_structures_batched

    assert isinstance(calculator, TorchSimCalculator)

    items = list(atoms_list)
    caller_pbcs = [[bool(x) for x in at.get_pbc()] for at in items]
    caller_constraints = [copy.deepcopy(at.constraints) for at in items]
    work_list = [
        prepare_atoms_for_calculator(at, context=context, error_cls=OptimizationError)
        for at in items
    ]
    if mode == "cell_only":
        frozen_per_system = [list(range(len(at))) for at in work_list]
    else:
        frozen_per_system = [frozen_indices_from_constraints(at) for at in items]

    effective_config = (
        config
        if config is not None
        else AdsorptionConfig(device=calculator._device or "cpu")
    )
    batch_results = relax_structures_batched(
        work_list,
        calculator._model,
        config=effective_config,
        mode=mode,
        optimizer_name=optimizer_name,
        fmax=fmax,
        steps=steps,
        frozen_indices_per_system=frozen_per_system,
        context=context,
    )
    out: list[Atoms | None] = []
    for res, frozen_i, orig_pbc, orig_constraints in zip(
        batch_results, frozen_per_system, caller_pbcs, caller_constraints, strict=True
    ):
        if res is None:
            out.append(None)
            continue
        relaxed_at, e_val, forces_i = res
        if (
            mode in ("ionic_only", "full")
            and forces_i is not None
            and len(forces_i) > 0
        ):
            frozen_set = set(frozen_i)
            active_idx = [i for i in range(len(forces_i)) if i not in frozen_set]
            if active_idx:
                max_f = float(np.max(np.linalg.norm(forces_i[active_idx], axis=1)))
                if max_f > fmax:
                    logger.warning(
                        "%s TorchSim relaxation did not converge within %d steps "
                        "(max force %.4f > fmax %.4f eV/A)",
                        context,
                        steps,
                        max_f,
                        fmax,
                    )
        # Restore caller constraints and PBC BEFORE snapshotting the precomputed
        # calculator state so ``calc.check_state(relaxed_at)`` stays clean on slabs.
        relaxed_at.set_constraint(copy.deepcopy(orig_constraints))
        relaxed_at.set_pbc(orig_pbc)
        relaxed_at.calc = TorchSimCalculator.from_precomputed(
            calculator._model,
            relaxed_at,
            energy=e_val,
            forces=forces_i,
            model_name=calculator._model_name,
            device=calculator._device,
            task_name=calculator._task_name,
            dispersion=calculator._dispersion,
            compute_stress=calculator._compute_stress,
        )
        out.append(relaxed_at)
    return out


def _relax_slab_structure(
    atoms: Atoms,
    calculator,
    *,
    mode: SLAB_RELAXATION_MODE,
    optimizer_name: SLAB_RELAXATION_OPTIMIZER,
    fmax: float,
    steps: int,
    config: AdsorptionConfig | None = None,
    context: str = "slab",
) -> Atoms:
    """Relax a slab using the selected mode and optimizer preset."""
    _validate_relaxation_settings(mode=mode, require_mode_opt_steps=False)
    if mode is None:
        raise ValueError("mode must be a valid relaxation mode, got None")
    if mode == "none":
        return atoms
    _validate_relaxation_settings(
        mode=mode,
        optimizer=optimizer_name,
        fmax=fmax,
        steps=steps,
        require_mode_opt_steps=True,
        require_fmax=True,
    )
    if calculator is None:
        raise ValueError(
            f"{context} relaxation mode={mode!r} requires a calculator, got None"
        )
    calculator = _ensure_stress_calculator(calculator, mode=mode, config=config)
    caller_pbc = [bool(x) for x in atoms.get_pbc()]
    if mode in ("cell_only", "full") and not any(caller_pbc):
        raise ValueError(
            f"{context} relaxation mode={mode!r} is not supported on non-periodic "
            "(0D nanoparticle) structures; use 'ionic_only' or 'none'"
        )
    if _can_relax_with_torchsim([atoms], calculator, mode=mode):
        [ts_relaxed] = _relax_structures_with_torchsim(
            [atoms],
            calculator,
            mode=mode,
            optimizer_name=optimizer_name,
            fmax=fmax,
            steps=steps,
            config=config,
            context=context,
        )
        if ts_relaxed is None:
            raise OptimizationError(
                f"{context} relaxation produced non-finite energy or forces "
                f"in mode={mode!r}"
            )
        return ts_relaxed

    optimizer_map = {"lbfgs": LBFGS, "bfgs": BFGS, "fire": FIRE}
    opt_cls = optimizer_map[optimizer_name]
    # Snapshot caller constraints so ASE relaxations (esp. ``cell_only``) cannot
    # strip them and break downstream frozen-substrate drift checks.
    caller_constraints = copy.deepcopy(atoms.constraints)
    relaxed = prepare_atoms_for_calculator(
        atoms,
        context=f"{context} relaxation",
        error_cls=OptimizationError,
    )
    relaxed.calc = calculator

    cell_mask = (
        np.array([1, 1, 0, 0, 0, 1], dtype=int)
        if caller_pbc == [True, True, False]
        else None
    )
    if mode == "ionic_only":
        dyn = opt_cls(relaxed, logfile=None)
    else:
        if mode == "cell_only":
            relaxed.set_constraint(FixAtoms(indices=list(range(len(relaxed)))))
        dyn = opt_cls(UnitCellFilter(relaxed, mask=cell_mask), logfile=None)

    try:
        converged = dyn.run(fmax=fmax, steps=steps)
        if not converged:
            logger.warning(
                "%s ASE relaxation did not converge within %d steps (fmax=%.4f eV/A)",
                context,
                steps,
                fmax,
            )
    except (OptimizationError, DependencyMissingError, GeometryValidationError):
        raise
    except (RuntimeError, ValueError) as exc:
        raise OptimizationError(
            f"{context} relaxation failed in mode={mode!r}: {exc}"
        ) from exc
    finally:
        # Restore the caller's constraints as a list (without splatting, so
        # len(caller_constraints) != 1 never raises TypeError).
        relaxed.set_constraint(copy.deepcopy(caller_constraints))
        # Keep stored substrate PBC as the material-aware flags (slab xy-only).
        relaxed.set_pbc(caller_pbc)

    if not (
        np.all(np.isfinite(relaxed.get_positions()))
        and np.all(np.isfinite(np.asarray(relaxed.get_cell(), dtype=float)))
    ):
        raise OptimizationError(
            f"{context} relaxation produced non-finite positions or cell in mode={mode!r}"
        )
    cached_results = getattr(calculator, "results", None)
    if isinstance(cached_results, dict) and "energy" in cached_results:
        try:
            cached_e = float(cached_results["energy"])
        except (TypeError, ValueError):
            cached_e = float("nan")
        if not math.isfinite(cached_e):
            raise OptimizationError(
                f"{context} relaxation produced non-finite energy {cached_results['energy']!r} "
                f"in mode={mode!r}"
            )

    return relaxed


def _raise_ranking_failure(
    message: str, ranking_failure: BaseException | None
) -> NoReturn:
    """Re-raise typed ranking failures or wrap unexpected errors in GeometryValidationError."""
    if ranking_failure is not None:
        if isinstance(
            ranking_failure,
            (
                DependencyMissingError,
                GeometryValidationError,
                OptimizationError,
                MemoryError,
            ),
        ):
            raise ranking_failure
        raise GeometryValidationError(
            f"{message}: {ranking_failure}"
        ) from ranking_failure
    raise GeometryValidationError(message)


def _rank_alloy_variants(
    variants: list[Atoms],
    *,
    calculator,
    keep_last_without_calculator: bool = False,
    context: str = "Variant",
) -> tuple[float, Atoms | None, BaseException | None]:
    """Pick the lowest-energy variant; batch via TorchSim when available."""
    best_energy = float("inf")
    best_atoms: Atoms | None = None
    ranking_failure: BaseException | None = None
    ts_model = getattr(calculator, "_model", None) if calculator is not None else None
    if (
        calculator is not None
        and variants
        and all(_has_valid_cached_energy(v) for v in variants)
    ):
        for variant in variants:
            assert variant.calc is not None
            energy = float(variant.calc.results["energy"])
            if not math.isfinite(energy):
                continue
            if energy < best_energy:
                best_energy = energy
                best_atoms = variant.copy()
        if best_atoms is not None:
            return best_energy, best_atoms, None

    if ts_model is not None and variants:
        # Lazy: importing metalsurfer.optimization pulls torch via _deps.
        from ..optimization import batch_static

        work_variants = [
            prepare_atoms_for_calculator(v, context=context) for v in variants
        ]
        try:
            results = batch_static(
                work_variants,
                ts_model,
                require_energy=False,
                require_finite_energy=False,
            )
        except (RuntimeError, OSError) as exc:
            logger.warning("Batched %s scoring failed: %s", context.lower(), exc)
            ranking_failure = exc
        else:
            for v, (energy, _forces) in enumerate(results):
                if energy is None or not np.isfinite(energy):
                    logger.warning(
                        "%s %d failed: non-finite energy %s", context, v, energy
                    )
                    continue
                if energy < best_energy:
                    best_energy = float(energy)
                    best_atoms = variants[v].copy()
            if best_atoms is not None:
                return best_energy, best_atoms, None

    for v, variant in enumerate(variants):
        best_energy, best_atoms, err = _consider_variant(
            variant,
            calculator=calculator,
            best_energy=best_energy,
            best_atoms=best_atoms,
            context=f"{context} {v}",
            keep_last_without_calculator=keep_last_without_calculator,
        )
        if ranking_failure is None and err is not None:
            ranking_failure = err
    if best_atoms is not None:
        return best_energy, best_atoms, None
    return best_energy, best_atoms, ranking_failure


def substitute_alloy(
    slab: Substrate | Atoms,
    host_symbol: str,
    guest_symbol: str,
    guest_fraction: float,
    calculator=None,
    n_variants: int = DEFAULT_SUBSTRATE_N_VARIANTS,
    seed: int | None = None,
    relax: bool = True,
    enforce_top_layer_fraction: bool = False,
    top_layer_tolerance: float | None = None,
    *,
    material_type: str | None = None,
    config: AdsorptionConfig,
    results_dir: str = "results",
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
) -> Substrate:
    """Randomly replace *guest_fraction* of *host_symbol* atoms with *guest_symbol*.

    Multiple random variants are generated and scored; the lowest-energy
    variant is kept.  If *relax* is ``True`` the chosen slab is relaxed
    with ``calculator`` before returning.

    When *enforce_top_layer_fraction* is ``True``, each random variant uses a
    constrained substitution pattern so the top surface layer composition
    follows *guest_fraction* as closely as possible (subject to integer site
    counts).

    Parameters
    ----------
    slab
        Substrate or ASE Atoms substrate.
    host_symbol
        Element symbol to replace.
    guest_symbol
        Element symbol to insert.
    guest_fraction
        Fraction of host atoms to replace.
    calculator
        Optional ASE calculator for energy ranking.
    n_variants
        Number of random variants to generate.
    seed
        Random seed.
    relax
        Whether to relax the best variant.
    enforce_top_layer_fraction
        Whether to enforce the fraction on the top surface layer.
    top_layer_tolerance
        Height tolerance for identifying the top layer in Å.
    material_type
        Material type string; required for bare ``Atoms``.
    config
        Adsorption configuration.
    results_dir
        Directory for output files.
    relaxation_mode
        Optional override for slab relaxation mode.
    relaxation_optimizer
        Optional override for slab relaxation optimizer.
    relaxation_fmax
        Optional override for slab relaxation force convergence.
    relaxation_steps
        Optional override for slab relaxation step budget.
    """
    slab = coerce_substrate(slab, material_type=material_type)

    _check_positive_int("n_variants", n_variants)
    _check_in_range("guest_fraction", guest_fraction, 0.0, 1.0)

    if seed is None:
        seed = config.seed

    base = slab.atoms.copy()
    host_indices = [
        i for i, s in enumerate(base.get_chemical_symbols()) if s == host_symbol
    ]
    n_replace = int(round(len(host_indices) * guest_fraction))

    if n_replace == 0 and guest_fraction > 0.0:
        raise ValueError(
            f"guest_fraction={guest_fraction} rounds to 0 replacements for "
            f"{len(host_indices)} {host_symbol!r} host atoms; "
            "increase guest_fraction or use guest_fraction=0 for no substitution"
        )
    if n_replace == 0:
        logger.info(
            "guest_fraction=%.2f yields 0 replacements; returning base slab",
            guest_fraction,
        )
        return Substrate(base, material_type=slab.material_type)

    rng = np.random.RandomState(seed)
    best_atoms = None

    top_host_indices: list[int] = []
    subsurface_host_indices: list[int] = []
    n_top_replace = 0
    n_sub_replace = 0
    if enforce_top_layer_fraction:
        tol = (
            top_layer_tolerance
            if top_layer_tolerance is not None
            else config.top_layer_tolerance
        )
        _check_positive("top_layer_tolerance", tol)

        top_set = set(
            identify_relaxable_surface_indices(
                base,
                material_type=slab.material_type,
                tolerance=float(tol),
            )
        )
        top_host_indices = [idx for idx in host_indices if idx in top_set]
        subsurface_host_indices = [idx for idx in host_indices if idx not in top_set]

        n_top_replace = min(
            int(round(len(top_host_indices) * guest_fraction)),
            n_replace,
            len(top_host_indices),
        )
        n_sub_replace = min(
            n_replace - n_top_replace,
            len(subsurface_host_indices),
        )

    variants: list[Atoms] = []
    seen_subsets: set[frozenset[int]] = set()
    effective_n_variants = 1 if calculator is None else n_variants
    for _v in range(effective_n_variants):
        replace_idx: np.ndarray = np.empty(0, dtype=int)
        subset_key: frozenset[int] = frozenset()
        for _attempt in range(_VARIANT_DEDUP_MAX_ATTEMPTS):
            if enforce_top_layer_fraction:
                top_choice = (
                    rng.choice(top_host_indices, size=n_top_replace, replace=False)
                    if n_top_replace > 0
                    else np.array([], dtype=int)
                )
                sub_choice = (
                    rng.choice(
                        subsurface_host_indices,
                        size=n_sub_replace,
                        replace=False,
                    )
                    if n_sub_replace > 0
                    else np.array([], dtype=int)
                )
                replace_idx = np.concatenate([top_choice, sub_choice]).astype(int)
            else:
                replace_idx = rng.choice(host_indices, size=n_replace, replace=False)
            subset_key = frozenset(int(x) for x in replace_idx.tolist())
            if subset_key not in seen_subsets:
                break
        if subset_key in seen_subsets and variants:
            continue
        seen_subsets.add(subset_key)
        variant = base.copy()
        syms = variant.get_chemical_symbols()
        for i in replace_idx:
            syms[i] = guest_symbol
        variant.set_chemical_symbols(syms)
        variants.append(variant)

    _, best_atoms, ranking_failure = _rank_alloy_variants(
        variants, calculator=calculator
    )

    if best_atoms is None:
        _raise_ranking_failure(
            "Failed to generate any valid alloy slab variants", ranking_failure
        )

    resolved_mode, opt_name, fmax, steps = _resolve_slab_relaxation_settings(
        config,
        relaxation_mode=relaxation_mode,
        relaxation_optimizer=relaxation_optimizer,
        relaxation_fmax=relaxation_fmax,
        relaxation_steps=relaxation_steps,
    )
    if relax and resolved_mode != "none" and calculator is not None:
        try:
            logger.info("Relaxing alloy slab geometry")
            best_atoms = _relax_slab_structure(
                best_atoms,
                calculator,
                mode=resolved_mode,
                optimizer_name=opt_name,
                fmax=fmax,
                steps=steps,
                config=config,
                context="substitute_alloy",
            )
            if _has_valid_cached_energy(best_atoms, allow_slab_pbc_flip=True):
                assert best_atoms.calc is not None
                post_energy = float(best_atoms.calc.results["energy"])
            else:
                work_post = prepare_atoms_for_calculator(
                    best_atoms,
                    context="substitute_alloy",
                    error_cls=OptimizationError,
                )
                work_post.calc = calculator
                post_energy = float(work_post.get_potential_energy())
            logger.info("Post-relax slab energy: %.4f eV", post_energy)
        except (OptimizationError, DependencyMissingError, GeometryValidationError):
            raise
        except (RuntimeError, ValueError) as exc:
            raise OptimizationError(f"Alloy slab relaxation failed: {exc}") from exc

    label = f"{host_symbol}_{guest_symbol}_{int(round(guest_fraction * 100))}"
    _save_reference_slab_artifacts(
        best_atoms,
        results_dir=results_dir,
        stem=f"clean_{label}_slab",
        write_vasp=config.write_vasp_inputs,
    )
    logger.info("Saved alloy slab (%s) to %s", label, results_dir)

    return Substrate(best_atoms, material_type=slab.material_type)


# ---------------------------------------------------------------------------
# Adatom deposition
# ---------------------------------------------------------------------------


def deposit_adatoms(
    slab: Substrate | Atoms,
    adatom_symbol: str,
    coverage_fraction: float,
    calculator=None,
    n_variants: int = DEFAULT_SUBSTRATE_N_VARIANTS,
    adsorption_height: float = DEFAULT_ADATOM_ADSORPTION_HEIGHT_ANG,
    min_adatom_separation: float | None = None,
    seed: int | None = None,
    results_dir: str = "results",
    *,
    material_type: str | None = None,
    config: AdsorptionConfig,
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
    top_layer_tolerance: float | None = None,
) -> Substrate:
    """Place *adatom_symbol* atoms at hollow sites above the top layer.

    Candidate hollow/pore sites come from the clustered unique-site catalog
    (same ``site_equivalence_tolerance`` path as molecular placement; not a
    separate hollow dedup). Placement height is
    ``site.xyz + site.normal * adsorption_height`` (normal-aware).
    *coverage_fraction* of the available sites are filled. The lowest-energy
    variant is kept. Optional relaxation presets can be applied to each
    generated adatom variant before energy ranking.

    Parameters
    ----------
    slab
        Substrate or ASE Atoms substrate.
    adatom_symbol
        Element symbol of the adatom.
    coverage_fraction
        Fraction of hollow sites to fill.
    calculator
        Optional ASE calculator for energy ranking.
    n_variants
        Number of random variants to generate.
    adsorption_height
        Height above the surface site in Å.
    min_adatom_separation
        Minimum distance between adatoms in Å.
    seed
        Random seed.
    results_dir
        Directory for output files.
    config
        Adsorption configuration.
    relaxation_mode
        Slab relaxation mode preset.
    relaxation_optimizer
        Optimizer preset for relaxation.
    relaxation_fmax
        Force convergence threshold for relaxation.
    relaxation_steps
        Maximum relaxation steps.
    """
    mode, opt_name, fmax, steps = _resolve_slab_relaxation_settings(
        config,
        relaxation_mode=relaxation_mode,
        relaxation_optimizer=relaxation_optimizer,
        relaxation_fmax=relaxation_fmax,
        relaxation_steps=relaxation_steps,
    )

    slab = coerce_substrate(slab, material_type=material_type)

    _check_positive_int("n_variants", n_variants)
    _check_in_range("coverage_fraction", coverage_fraction, 0.0, 1.0)
    _check_non_negative("adsorption_height", adsorption_height)
    if min_adatom_separation is not None:
        _check_positive("min_adatom_separation", min_adatom_separation)
    if top_layer_tolerance is not None:
        _check_positive("top_layer_tolerance", top_layer_tolerance)

    if coverage_fraction == 0.0:
        logger.info(
            "coverage_fraction=0; no adatoms added; re-applying surface constraints "
            "and clearing finalized"
        )
        frozen = apply_surface_constraints(
            slab.atoms.copy(),
            material_type=slab.material_type,
        )
        return Substrate(frozen, material_type=slab.material_type, finalized=False)
    if mode != "none" and calculator is None:
        raise ValueError(
            f"deposit_adatoms relaxation mode={mode!r} requires a calculator"
        )

    if seed is None:
        seed = config.seed

    base = slab.atoms.copy()
    cell = np.asarray(base.get_cell(), dtype=float)
    top_tol = (
        top_layer_tolerance
        if top_layer_tolerance is not None
        else config.top_layer_tolerance
    )

    top_indices = np.asarray(
        identify_relaxable_surface_indices(
            base,
            material_type=slab.material_type,
            tolerance=float(top_tol),
        ),
        dtype=int,
    )
    if len(top_indices) < 3:
        raise GeometryValidationError(
            "Cannot identify top surface layer for adatom placement "
            f"(found {len(top_indices)} surface atoms with tolerance {top_tol} A "
            f"for material_type={slab.material_type!r})"
        )

    candidate_sites = get_hollow_sites_for_adatoms(
        base,
        top_layer_tolerance=top_tol,
        material_type=slab.material_type,
        site_generator=config.site_generator,
        probe_radius=config.site_probe_radius,
        contact_tolerance=config.site_contact_tolerance,
        include_voids=config.site_include_voids,
        void_min_clearance=(
            DEFAULT_SITE_VOID_MIN_CLEARANCE
            if config.site_void_min_clearance is None
            else float(config.site_void_min_clearance)
        ),
        void_max_distance=float(config.binding_distance_threshold),
        site_equivalence_tolerance=config.site_equivalence_tolerance,
        side_policy=config.side_policy,
        n_jobs=config.n_jobs,
    )

    if not candidate_sites:
        raise GeometryValidationError(
            "No candidate hollow sites found for adatom placement"
        )

    n_place = max(
        1, int(round(coverage_fraction * len(candidate_sites)))
    )  # >=1 guaranteed since coverage_fraction > 0

    if min_adatom_separation is None:
        sym_r = _get_covalent_radius(adatom_symbol)
        if sym_r is None:
            raise GeometryValidationError(
                f"Unknown covalent radius for adatom symbol {adatom_symbol!r}; "
                "pass min_adatom_separation explicitly"
            )
        min_adatom_separation = 2.0 * float(sym_r)
    min_adatom_separation = float(min_adatom_separation)

    rng = np.random.RandomState(seed)
    candidate_variants: list[Atoms] = []
    variant_counts: list[int] = []

    pbc_arr = np.asarray(material_aware_pbc(slab.material_type), dtype=bool)
    n_cand = len(candidate_sites)
    cand_pos = np.empty((n_cand, 3), dtype=float)
    for idx_s, site in enumerate(candidate_sites):
        cand_pos[idx_s] = site.xyz + float(adsorption_height) * unit_normal(site.normal)

    sep_sq = float(min_adatom_separation) * float(min_adatom_separation)
    diffs = cand_pos[:, None, :] - cand_pos[None, :, :]
    if bool(np.any(pbc_arr)) and cell_has_volume(cell):
        diffs = minimum_image_cartesian_delta(diffs, cell, pbc_arr)
    clashes = np.einsum("ijk,ijk->ij", diffs, diffs) < sep_sq

    seen_adatom_subsets: set[frozenset[int]] = set()
    for _v in range(n_variants):
        best_indices: list[int] = []
        best_is_new = False
        for _attempt in range(_VARIANT_DEDUP_MAX_ATTEMPTS):
            order = rng.permutation(n_cand)
            chosen: list[int] = []
            for raw_i in order:
                i_int = int(raw_i)
                if any(bool(clashes[i_int, prev]) for prev in chosen):
                    continue
                chosen.append(i_int)
                if len(chosen) >= n_place:
                    break
            subset_key = frozenset(chosen)
            is_new = subset_key not in seen_adatom_subsets
            if (len(chosen), is_new) > (len(best_indices), best_is_new):
                best_indices = chosen
                best_is_new = is_new
            if len(chosen) >= n_place and is_new:
                break
        n_accepted = len(best_indices)
        if n_accepted == 0:
            raise GeometryValidationError(
                "deposit_adatoms: could not place any adatoms at min separation "
                f"{min_adatom_separation:.2f} A "
                f"(requested {n_place} of {n_cand} candidate sites)"
            )
        best_key = frozenset(best_indices)
        if best_key in seen_adatom_subsets and candidate_variants:
            continue
        seen_adatom_subsets.add(best_key)
        if n_accepted < n_place:
            logger.warning(
                "deposit_adatoms: achieved coverage %d/%d sites at min separation "
                "%.2f A (requested %d); continuing with the achievable count",
                n_accepted,
                n_place,
                min_adatom_separation,
                n_place,
            )
        variant = base.copy()
        adatoms = Atoms(
            symbols=[adatom_symbol] * n_accepted,
            positions=cand_pos[best_indices].copy(),
        )
        adatoms.set_cell(variant.get_cell())
        adatoms.set_pbc(variant.get_pbc())
        variant += adatoms
        candidate_variants.append(variant)
        variant_counts.append(n_accepted)

    if len(set(variant_counts)) > 1:
        max_accepted = max(variant_counts)
        candidate_variants = [
            var
            for var, cnt in zip(candidate_variants, variant_counts, strict=True)
            if cnt == max_accepted
        ]

    relaxed_variants: list[Atoms] = []
    if calculator is not None and mode != "none":
        calculator = _ensure_stress_calculator(calculator, mode=mode, config=config)
        if _can_relax_with_torchsim(candidate_variants, calculator, mode=mode):
            batched = _relax_structures_with_torchsim(
                candidate_variants,
                calculator,
                mode=mode,
                optimizer_name=opt_name,
                fmax=fmax,
                steps=steps,
                config=config,
                context="deposit_adatoms",
            )
            for v, item in enumerate(batched):
                if item is None:
                    logger.warning(
                        "deposit_adatoms variant %d produced non-finite energy/forces; skipping",
                        v,
                    )
                    continue
                relaxed_variants.append(item)
            if not relaxed_variants:
                raise OptimizationError(
                    f"deposit_adatoms relaxation failed for all {len(batched)} variants "
                    f"in mode={mode!r}"
                )
        else:
            last_opt_err: OptimizationError | None = None
            for v, variant in enumerate(candidate_variants):
                try:
                    relaxed_variants.append(
                        _relax_slab_structure(
                            variant,
                            calculator,
                            mode=mode,
                            optimizer_name=opt_name,
                            fmax=fmax,
                            steps=steps,
                            config=config,
                            context=f"deposit_adatoms variant {v}",
                        )
                    )
                except OptimizationError as exc:
                    logger.warning(
                        "deposit_adatoms variant %d relaxation failed; skipping: %s",
                        v,
                        exc,
                    )
                    last_opt_err = exc
            if not relaxed_variants:
                raise OptimizationError(
                    f"deposit_adatoms relaxation failed for all "
                    f"{len(candidate_variants)} variants in mode={mode!r}"
                ) from last_opt_err
    else:
        relaxed_variants = candidate_variants

    best_energy, best_atoms, ranking_failure = _rank_alloy_variants(
        relaxed_variants,
        calculator=calculator,
        keep_last_without_calculator=True,
        context="Adatom variant",
    )

    if best_atoms is None:
        _raise_ranking_failure(
            "Failed to generate any valid adatom-deposited slab", ranking_failure
        )

    # Base-slab FixAtoms indices become stale after atoms are appended; refresh
    # constraints after relaxation and before writing reference POSCAR/XYZ files.
    best_atoms = apply_surface_constraints(
        best_atoms,
        material_type=slab.material_type,
    )
    pct = int(round(coverage_fraction * 100))
    label = f"{adatom_symbol}{pct}"
    _save_reference_slab_artifacts(
        best_atoms,
        results_dir=results_dir,
        stem=f"clean_slab_{label}",
        write_vasp=config.write_vasp_inputs,
    )
    if np.isfinite(best_energy):
        logger.info(
            "Created adatom-deposited slab (%s, %.0f%%): E=%.4f eV",
            adatom_symbol,
            coverage_fraction * 100,
            best_energy,
        )
    else:
        logger.info(
            "Created adatom-deposited slab (%s, %.0f%%) without energy ranking",
            adatom_symbol,
            coverage_fraction * 100,
        )

    return Substrate(best_atoms, material_type=slab.material_type)


# ---------------------------------------------------------------------------
# Molecule-aware slab auto-sizing
# ---------------------------------------------------------------------------


def _molecule_diameter(conformers: list[Atoms]) -> float:
    """Maximum pairwise interatomic distance across all conformer geometries."""
    max_dist = 0.0
    for conf in conformers:
        pos = np.asarray(conf.get_positions(), dtype=float)
        if not np.all(np.isfinite(pos)):
            raise GeometryValidationError(
                "Conformer contains non-finite atomic positions"
            )
        if len(pos) < 2:
            continue
        max_dist = max(max_dist, float(np.max(pdist(pos))))
    return max_dist


def _perpendicular_heights_2d(cell: np.ndarray) -> tuple[float, float]:
    """Perpendicular heights of the 3D in-plane parallelogram ``(cell[0], cell[1])``.

    For cell vectors *a* = ``cell[0]`` and *b* = ``cell[1]``:

    * ``h_a`` = perpendicular distance between the sides parallel to *a*
      (``||a x b|| / ||a||``, scaled by ``ny``).
    * ``h_b`` = perpendicular distance between the sides parallel to *b*
      (``||a x b|| / ||b||``, scaled by ``nx``).

    When the cell is repeated ``(nx, ny, 1)``, the new heights are
    ``ny * h_a`` and ``nx * h_b``.
    """
    basis = np.asarray(cell[:2], dtype=float)
    if (
        float(np.linalg.norm(basis[0])) <= SURFACE_CELL_GEOM_DET_EPS
        or float(np.linalg.norm(basis[1])) <= SURFACE_CELL_GEOM_DET_EPS
    ):
        raise GeometryValidationError("2D cell vectors are degenerate or zero-length")
    spacings = reciprocal_plane_spacings(basis)
    return float(spacings[1]), float(spacings[0])


def _compute_minimum_supercell_3d(
    cell: np.ndarray,
    molecule_diameter: float,
    min_separation: float = MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
) -> tuple[int, int, int]:
    """Minimal ``(nx, ny, nz)`` repeat factors for a 3D periodic porous cell."""
    if not cell_has_volume(cell):
        raise GeometryValidationError(
            "3D porous cell is degenerate or zero-volume; cannot compute supercell"
        )
    spacings = reciprocal_plane_spacings(cell)
    if np.any(~np.isfinite(spacings)) or np.any(spacings <= SURFACE_CELL_GEOM_DET_EPS):
        raise GeometryValidationError(
            "3D cell reciprocal plane spacings are degenerate; cannot compute supercell"
        )
    required = molecule_diameter + min_separation
    nx = max(1, math.ceil(required / float(spacings[0])))
    ny = max(1, math.ceil(required / float(spacings[1])))
    nz = max(1, math.ceil(required / float(spacings[2])))
    return (nx, ny, nz)


def compute_minimum_supercell(
    cell: np.ndarray,
    molecule_diameter: float,
    min_separation: float = MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
) -> tuple[int, int]:
    """Minimal ``(nx, ny)`` repeat factors ensuring PBC image separation.

    The cell is repeated so that both perpendicular heights of the
    in-plane parallelogram exceed ``molecule_diameter + min_separation``.

    Parameters
    ----------
    cell
        3x3 cell matrix.
    molecule_diameter
        Maximum adsorbate diameter in Å.
    min_separation
        Minimum image separation in Å.
    """
    required = molecule_diameter + min_separation
    h_a, h_b = _perpendicular_heights_2d(cell)
    if h_a <= SURFACE_CELL_GEOM_DET_EPS or h_b <= SURFACE_CELL_GEOM_DET_EPS:
        raise GeometryValidationError(
            "Cell perpendicular heights are degenerate; cannot compute minimum supercell"
        )
    # ny repeats scale h_a (perp to a); nx repeats scale h_b (perp to b)
    ny = max(1, math.ceil(required / h_a))
    nx = max(1, math.ceil(required / h_b))
    return (nx, ny)


def auto_resize_substrate_for_molecule(
    substrate: Substrate | Atoms,
    conformers: list[Atoms],
    min_separation: float = MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
    *,
    material_type: str | None = None,
) -> tuple[Substrate, bool]:
    """Resize *substrate* along periodic axes so periodic images are well separated.

    Non-periodic 0D nanoparticles are never repeated (repeating would duplicate
    the cluster). Porous 3D frameworks expand across ``(nx, ny, nz)``; 2D slabs
    expand in-plane across ``(nx, ny, 1)``.

    Returns ``(substrate, was_resized)`` where *was_resized* is ``True``
    when the cell was expanded.

    Parameters
    ----------
    substrate
        Substrate or ASE Atoms substrate.
    conformers
        List of conformer ASE Atoms.
    min_separation
        Minimum image separation in Å.
    material_type
        Material type string; required for bare ``Atoms``.
    """
    substrate = coerce_substrate(substrate, material_type=material_type)

    if substrate.material_type == "nanoparticle":
        return substrate, False

    diameter = _molecule_diameter(conformers)
    cell = np.array(substrate.atoms.get_cell(), dtype=float)
    if substrate.material_type == "porous":
        repeats = _compute_minimum_supercell_3d(cell, diameter, min_separation)
    else:
        nx, ny = compute_minimum_supercell(cell, diameter, min_separation)
        repeats = (nx, ny, 1)

    if repeats == (1, 1, 1):
        return substrate, False

    new_atoms = substrate.atoms.repeat(repeats)
    logger.info(
        "Auto-resized substrate by %s for molecule diameter %.2f A "
        "(min separation %.2f A): %d -> %d atoms",
        repeats,
        diameter,
        min_separation,
        len(substrate.atoms),
        len(new_atoms),
    )
    return Substrate(new_atoms, material_type=substrate.material_type), True
