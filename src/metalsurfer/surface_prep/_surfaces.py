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
    _face_sign_from_gaps,
    _vacuum_gaps_with_normal,
    mic_pairwise_deltas_and_distances,
    reciprocal_plane_spacings,
    slab_normal,
)
from .._numeric_defaults import (
    CELL_DET_EPS,
    DEFAULT_ADATOM_ADSORPTION_HEIGHT_ANG,
    DEFAULT_BOTTOM_ANCHOR_MAX_OFFSET_ANG,
    DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS,
    DEFAULT_BULK_MILLER_INDICES,
    DEFAULT_BULK_SUPERCELL,
    DEFAULT_SITE_VOID_MIN_CLEARANCE,
    DEFAULT_SLAB_TOP_VACUUM_ANG,
    DEFAULT_SUBSTRATE_N_VARIANTS,
    DEFAULT_TOP_LAYER_TOLERANCE,
    FRAME_REF_ALIGNMENT_DOT_THRESHOLD,
    MIN_CALCULATOR_CELL_C_ANG,
    MIN_PBC_IMAGE_SEPARATION_DEFAULT_ANGSTROM,
    MIN_VALIDATED_SLAB_VACUUM_FRACTION,
    SLAB_VACUUM_FACE_MARGIN_ANG,
    SURFACE_CELL_GEOM_DET_EPS,
)
from .._utils import cell_has_volume, check_non_negative_int
from ..config import (
    SLAB_RELAXATION_MODE,
    SLAB_RELAXATION_OPTIMIZER,
    AdsorptionConfig,
    _check_in_range,
    _check_non_negative,
    _check_positive,
    _check_positive_int,
    _validate_miller_and_supercell,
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
    validate_slab_c_spacing,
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
_SLAB_2D_CELL_VOIGT_MASK: tuple[int, ...] = (1, 1, 0, 0, 0, 1)
_MIN_SURFACE_ATOMS_FOR_ADATOMS: int = 3
_MIN_UNWRAP_VACUUM_GAP_ANG: float = 4.0
_UNWRAP_INTERLAYER_GAP_FLOOR_ANG: float = 0.5
_UNWRAP_VACUUM_GAP_RATIO: float = 1.8


def _vacuum_margins_ang(atoms: Atoms) -> np.ndarray:
    """Vacuum margin (Å) along each lattice plane normal from fractional spans."""
    cell = np.asarray(atoms.get_cell(), dtype=float)
    frac = atoms.get_scaled_positions(wrap=False)
    return reciprocal_plane_spacings(cell) * (
        1.0 - (np.max(frac, axis=0) - np.min(frac, axis=0))
    )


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
    if not np.all(np.isfinite(cell)):
        raise GeometryValidationError("Substrate contains non-finite cell vectors")
    n_hat = slab_normal(cell)
    c_proj = float(np.dot(cell[2], n_hat))
    c_perp = abs(c_proj)
    pos_changed = False
    unwrapped = False

    # Unwrap slabs that straddle the periodic c-face (vacuum left inside the
    # slab) by shifting split atoms along cell[2] so the slab is contiguous.
    if bool(aligned.pbc[2]) and c_perp > CELL_DET_EPS and len(pos) > 1:
        u_hat = n_hat if c_proj >= 0.0 else -n_hat
        h_u = pos @ u_hat
        raw_span = float(np.max(h_u) - np.min(h_u))
        k_wrap = np.floor(h_u / c_perp)
        h_mod = h_u - k_wrap * c_perp
        h_sorted = np.sort(h_mod)
        internal_gaps = np.diff(h_sorted)
        wrap_gap = float((h_sorted[0] + c_perp) - h_sorted[-1])
        best_idx = int(np.argmax(internal_gaps))
        best_internal = float(internal_gaps[best_idx])
        layer_gaps = internal_gaps[internal_gaps > _UNWRAP_INTERLAYER_GAP_FLOOR_ANG]
        distinct_from_bulk = True
        if len(layer_gaps) >= 2:
            second_largest = float(np.partition(layer_gaps, -2)[-2])
            distinct_from_bulk = best_internal > (
                _UNWRAP_VACUUM_GAP_RATIO * second_largest
            )
        if (
            best_internal >= _MIN_UNWRAP_VACUUM_GAP_ANG
            and best_internal > wrap_gap + DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS
            and (c_perp - best_internal)
            < raw_span - DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS
            and distinct_from_bulk
        ):
            cut = float(h_sorted[best_idx])
            steps = -k_wrap + np.where(h_mod <= cut, 1.0, 0.0)
            pos = pos + steps[:, None] * cell[2][None, :]
            aligned.set_positions(pos, apply_constraint=False)
            pos_changed = True
            unwrapped = True

    heights = pos @ n_hat
    h_min = float(np.min(heights))
    h_max = float(np.max(heights))

    vac_minus = 0.0
    vac_plus = 0.0
    if c_perp > 0.0:
        vac_minus, vac_plus = _vacuum_gaps_with_normal(
            pos, cell, n_hat, robust_core=True
        )
        vacuum_below, vacuum_above = (
            (vac_minus, vac_plus) if c_proj >= 0.0 else (vac_plus, vac_minus)
        )
        if not unwrapped and _face_sign_from_gaps(vacuum_below, vacuum_above) < 0.0:
            logger.warning(
                "Slab has more vacuum below the substrate (%.1f A) than above "
                "(%.1f A); re-aligning to bottom-anchored layout with vacuum "
                "above max(z)",
                vacuum_below,
                vacuum_above,
            )

    cell_changed = False
    if c_proj < -CELL_DET_EPS:
        if vac_minus >= vac_plus - SLAB_VACUUM_FACE_MARGIN_ANG:
            # +cell[2] (along -n_hat) already faces the vacuum-rich side; swap
            # cell[0] and cell[1] to restore right-handedness without inverting
            # which slab face is exposed.
            cell[0], cell[1] = cell[1].copy(), cell[0].copy()
            n_hat = slab_normal(cell)
            c_proj = float(np.dot(cell[2], n_hat))
            heights = pos @ n_hat
            h_min = float(np.min(heights))
            h_max = float(np.max(heights))
        else:
            cell[2] = -cell[2]
            c_proj = -c_proj
        cell_changed = True

    if abs(h_min) > DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS:
        pos = pos.copy() - h_min * n_hat
        # FairChem slabs may carry FixAtoms; bypass so the whole slab shifts.
        aligned.set_positions(pos, apply_constraint=False)
        h_max -= h_min
        pos_changed = True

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
    elif not pos_changed and atoms.calc is not None:
        aligned.calc = atoms.calc

    return aligned


def apply_surface_constraints(
    atoms: Atoms,
    *,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float = DEFAULT_TOP_LAYER_TOLERANCE,
    material_type: str,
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
    """
    result = atoms.copy()
    frozen = compute_frozen_indices(
        result,
        relax_top_layer=relax_top_layer,
        freeze_symbols=freeze_symbols,
        top_layer_tolerance=top_layer_tolerance,
        material_type=material_type,
    )
    if relax_top_layer and not frozen and len(result) > 0:
        logger.warning(
            "relax_top_layer=True left no atoms frozen (tolerance=%.3f A, "
            "material_type=%s); freezing entire substrate instead",
            top_layer_tolerance,
            material_type,
        )
        frozen = list(range(len(result)))
    other_constraints = [c for c in result.constraints if not isinstance(c, FixAtoms)]
    result.set_constraint([*other_constraints, FixAtoms(indices=frozen)])
    if atoms.calc is not None:
        result.calc = atoms.calc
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
    if len(atoms) == 0:
        raise GeometryValidationError("Substrate has no atoms")
    cell = np.asarray(atoms.get_cell(), dtype=float)
    if not cell_has_volume(cell):
        if bool(np.any(cell != 0.0)):
            raise GeometryValidationError(
                "Nanoparticle simulation cell is singular (zero volume). "
                "Provide a valid 3D orthorhombic box or clear the cell."
            )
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
    if not np.all(np.isfinite(cell)):
        raise GeometryValidationError("Substrate contains non-finite cell vectors")

    require_atoms_pbc_matches_material(substrate, material_type, context="Substrate")

    if material_type in ("slab", "porous") and not cell_has_volume(
        cell, eps=SURFACE_CELL_GEOM_DET_EPS
    ):
        cell_det = float(np.linalg.det(cell)) if cell.shape == (3, 3) else 0.0
        raise GeometryValidationError(
            f"Substrate cell is degenerate (det={cell_det:.2e}). "
            "Provide a non-zero periodic cell during preparation."
        )

    if material_type == "slab":
        n_hat = slab_normal(cell)
        heights = pos @ n_hat
        h_min = float(np.min(heights))
        h_max = float(np.max(heights))
        if require_bottom_anchor and abs(h_min) > DEFAULT_BOTTOM_ANCHOR_MAX_OFFSET_ANG:
            raise GeometryValidationError(
                f"Substrate is not bottom-anchored (min(h)={h_min:.3f} A; expected ~0). "
                "Call ensure_slab_z_alignment during substrate preparation."
            )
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
        c_proj = float(np.dot(cell[2], n_hat))
        c_perp = abs(c_proj)
        if c_perp <= SURFACE_CELL_GEOM_DET_EPS:
            raise GeometryValidationError(
                "Slab cell c-vector perpendicular height must be positive"
            )
        if require_bottom_anchor and c_proj <= 0.0:
            raise GeometryValidationError(
                "Slab cell is left-handed (det <= 0; c-vector projects "
                "negatively along slab_normal = a x b). Call "
                "ensure_slab_z_alignment or flip/swap cell vectors to restore "
                "a right-handed cell."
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
        validate_slab_c_spacing(
            cell,
            context="validate_substrate",
            error_cls=GeometryValidationError,
            c_perp=c_perp,
        )
    elif material_type == "nanoparticle":
        _validate_nanoparticle_box_margin(substrate, config)

    _warn_missing_fixatoms(substrate)
    if conformers and material_type != "nanoparticle":
        validate_substrate_conformer_sizing(
            substrate, conformers=conformers, config=config, material_type=material_type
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

    diameter = _molecule_diameter(conformers)
    if resolved_material == "nanoparticle":
        _validate_nanoparticle_box_margin(atoms, config)
        return
    repeats = _minimum_repeats(
        cell, diameter, config.min_pbc_image_separation, resolved_material
    )
    if repeats != (1, 1, 1):
        scope = "Periodic" if resolved_material == "porous" else "In-plane periodic"
        raise GeometryValidationError(
            f"{scope} image separation is too small for adsorbate "
            f"diameter {diameter:.1f} A (needs repeat at least {repeats}). "
            "Call auto_resize_substrate_for_molecule during substrate preparation."
        )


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
        if len(slab.atoms) == 0:
            raise GeometryValidationError("Substrate has no atoms")
        _warn_missing_fixatoms(slab.atoms)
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
    miller_indices: Sequence[int] = DEFAULT_BULK_MILLER_INDICES,
    supercell: Sequence[int] = DEFAULT_BULK_SUPERCELL,
    results_dir: str = "results",
    calculator=None,
    *,
    material_type: str,
    config: AdsorptionConfig,
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
    termination_index: int = 0,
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
    termination_index:
        Index into the terminations returned by FairChem (default ``0``).
    """
    validate_material_type(material_type)
    termination_index = check_non_negative_int("termination_index", termination_index)
    miller_tuple, supercell_tuple = _validate_miller_and_supercell(
        miller_indices,
        supercell,
        material_type=material_type,
        slab_c_error_cls=GeometryValidationError,
    )
    if miller_tuple is None:
        raise ValueError("miller_indices must not be None")
    if supercell_tuple is None:
        raise ValueError("supercell must not be None")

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
    if termination_index >= len(slabs):
        raise ValueError(
            f"termination_index={termination_index} is out of range for "
            f"{len(slabs)} slab termination(s) returned for {bulk_id!r} "
            f"Miller {miller_tuple}"
        )
    if len(slabs) > 1:
        logger.warning(
            "FairChem returned %d slab terminations for %s Miller %s; "
            "selecting termination %d",
            len(slabs),
            bulk_id,
            miller_tuple,
            termination_index,
        )
    slab = slabs[termination_index]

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
            material_type=material_type,
        )
        if material_type == "slab":
            slab.atoms = ensure_slab_z_alignment(slab.atoms)

    _save_reference_slab_artifacts(
        slab.atoms,
        results_dir=results_dir,
        stem=_reference_slab_stem("clean"),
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
    container = coerce_substrate(atoms, material_type=material_type, copy=True)
    if material_type == "slab" and align:
        container.atoms = ensure_slab_z_alignment(container.atoms)
    container.atoms.set_pbc(material_aware_pbc(material_type))
    return container


# ---------------------------------------------------------------------------
# Alloy substitution
# ---------------------------------------------------------------------------


def _round_half_up(value: float) -> int:
    """Round non-negative *value* half-up (avoids Python banker's rounding)."""
    return int(math.floor(float(value) + 0.5))


def _reference_slab_stem(
    kind: str,
    *,
    host: str = "",
    guest: str = "",
    symbol: str = "",
    fraction: float = 0.0,
) -> str:
    """Canonical filename stem for reference slab XYZ/POSCAR artifacts."""
    pct = _round_half_up(fraction * 100)
    if kind == "alloy":
        return f"clean_{host}_{guest}_{pct}_slab"
    if kind == "adatom":
        return f"clean_slab_{symbol}{pct}"
    return "clean_slab"


def _consider_variant(
    candidate: Atoms,
    *,
    calculator,
    best_energy: float,
    best_atoms: Atoms | None,
    context: str,
    material_type: str | None = None,
) -> tuple[float, Atoms | None, BaseException | None]:
    """Update best variant when *candidate* is better (or first without calculator)."""
    if calculator is None:
        if best_atoms is None:
            return best_energy, candidate.copy(), None
        return best_energy, best_atoms, None
    try:
        work = prepare_atoms_for_calculator(
            candidate,
            context=context or "Variant",
            material_type=material_type,
        )
        work.calc = calculator
        energy = float(work.get_potential_energy())
        if not math.isfinite(energy):
            raise ValueError(f"non-finite energy {energy}")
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
    _validate_relaxation_settings(
        mode,
        opt,
        fmax,
        steps,
        prefix="relaxation_",
        require_mode_opt_steps=True,
        require_fmax=True,
    )
    return mode, opt, float(fmax), int(steps)


def _cached_calc_matches(calc: Any, calculator: Any) -> bool:
    """Return True when cached *calc* matches *calculator* identity or model."""
    if calculator is None or calc is calculator:
        return True
    if (
        getattr(calculator, "_model", None) is None
        or getattr(calc, "_model", None) is None
    ):
        return False
    from ..optimization import TorchSimCalculator

    return (
        isinstance(calculator, TorchSimCalculator)
        and isinstance(calc, TorchSimCalculator)
        and calc._model is calculator._model
    )


def _has_valid_cached_energy(
    atoms: Atoms,
    *,
    allow_slab_pbc_flip: bool = False,
    calculator: Any = None,
    calc_override: Any = None,
) -> bool:
    """Return True when *atoms* already carries a valid finite cached calculator energy."""
    calc = atoms.calc if calc_override is None else calc_override
    if calc is None or not callable(getattr(calc, "check_state", None)):
        return False
    if not _cached_calc_matches(calc, calculator):
        return False
    results = getattr(calc, "results", None)
    if not isinstance(results, dict) or "energy" not in results:
        return False
    try:
        energy = float(results["energy"])
    except (TypeError, ValueError):
        return False
    if not math.isfinite(energy):
        return False
    try:
        changes = calc.check_state(atoms)
    except Exception:
        return False
    if not changes:
        return True
    if (
        allow_slab_pbc_flip
        and list(changes) == ["pbc"]
        and (calc_atoms := getattr(calc, "atoms", None)) is not None
    ):
        pair = {
            tuple(map(bool, atoms.get_pbc())),
            tuple(map(bool, calc_atoms.get_pbc())),
        }
        return pair == {(True, True, True), (True, True, False)}
    return False


def _can_relax_with_torchsim(
    atoms_list: Sequence[Atoms],
    calculator: object,
    *,
    mode: SLAB_RELAXATION_MODE,
    material_type: str | None = None,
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
        if material_type in ("slab", "nanoparticle"):
            return False
        return all(all(at.get_pbc()) for at in atoms_list)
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
        and not bool(getattr(calculator, "_compute_stress", True))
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
            logger.warning(
                "Relaxation mode=%r requires stress computation, but the provided "
                "TorchSimCalculator (%s on %s) has compute_stress=False; loading a "
                "duplicate compute_stress=True model instance alongside the existing "
                "calculator (pass compute_stress=True to setup_single_model to avoid "
                "extra memory usage)",
                mode,
                calculator._model_name,
                device,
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
    material_type: str | None = None,
) -> list[Atoms | None]:
    """Batch-relax *atoms_list* via TorchSim, restoring caller PBC and constraints."""
    from ..optimization import TorchSimCalculator
    from ..optimization._optimize import relax_structures_batched

    assert isinstance(calculator, TorchSimCalculator)

    items = list(atoms_list)
    caller_pbcs = [[bool(x) for x in at.get_pbc()] for at in items]
    caller_constraints = [copy.deepcopy(at.constraints) for at in items]
    work_list = [
        prepare_atoms_for_calculator(
            at,
            context=context,
            error_cls=OptimizationError,
            material_type=material_type,
        )
        for at in items
    ]
    frozen_per_system = (
        None
        if mode == "cell_only"
        else [frozen_indices_from_constraints(at) for at in items]
    )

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
    for res, orig_pbc, orig_constraints in zip(
        batch_results,
        caller_pbcs,
        caller_constraints,
        strict=True,
    ):
        if res is None:
            out.append(None)
            continue
        relaxed_at, e_val, forces_i, stress_i = res
        # Restore caller constraints and PBC BEFORE snapshotting the precomputed
        # calculator state so ``calc.check_state(relaxed_at)`` stays clean on slabs.
        relaxed_at.set_constraint(copy.deepcopy(orig_constraints))
        relaxed_at.set_pbc(orig_pbc)
        relaxed_at.calc = TorchSimCalculator.from_precomputed(
            calculator._model,
            relaxed_at,
            energy=e_val,
            forces=forces_i,
            stress=stress_i,
            model_name=calculator._model_name,
            device=calculator._device,
            task_name=calculator._task_name,
            dispersion=calculator._dispersion,
            compute_stress=calculator._compute_stress,
        )
        out.append(relaxed_at)
    return out


def _validate_relax_pbc(
    atoms_list: Sequence[Atoms],
    mode: str,
    context: str,
    *,
    material_type: str | None = None,
) -> None:
    if mode not in ("cell_only", "full"):
        return
    if material_type == "nanoparticle":
        raise ValueError(
            f"{context} relaxation mode={mode!r} is not supported on non-periodic "
            "(0D nanoparticle) structures; use 'ionic_only' or 'none'"
        )
    for at in atoms_list:
        if not any(at.get_pbc()):
            raise ValueError(
                f"{context} relaxation mode={mode!r} is not supported on non-periodic "
                "(0D nanoparticle) structures; use 'ionic_only' or 'none'"
            )


def _warn_if_all_atoms_frozen_for_ionic(
    atoms: Atoms, *, mode: SLAB_RELAXATION_MODE, context: str
) -> None:
    if (
        mode == "ionic_only"
        and len(atoms) > 0
        and len(frozen_indices_from_constraints(atoms)) >= len(atoms)
    ):
        logger.warning(
            "%s relaxation mode='ionic_only' with all %d atoms frozen by FixAtoms; "
            "ionic relaxation is a no-op",
            context,
            len(atoms),
        )


def _relax_slab_ase_single(
    atoms: Atoms,
    calculator,
    *,
    mode: SLAB_RELAXATION_MODE,
    optimizer_name: SLAB_RELAXATION_OPTIMIZER,
    fmax: float,
    steps: int,
    context: str,
    material_type: str | None = None,
) -> Atoms:
    """Relax one substrate via ASE (assumes validated settings and stress-capable calc)."""
    opt_cls = {"lbfgs": LBFGS, "bfgs": BFGS, "fire": FIRE}[optimizer_name]
    caller_pbc = [bool(x) for x in atoms.get_pbc()]
    caller_constraints = copy.deepcopy(atoms.constraints)
    relaxed = prepare_atoms_for_calculator(
        atoms,
        context=f"{context} relaxation",
        error_cls=OptimizationError,
        material_type=material_type,
    )
    relaxed.calc = calculator

    cell_mask: np.ndarray | None = None
    if mode != "ionic_only" and (
        material_type == "slab" or caller_pbc == [True, True, False]
    ):
        n_hat = slab_normal(np.asarray(relaxed.get_cell(), dtype=float))
        if abs(float(n_hat[2])) <= FRAME_REF_ALIGNMENT_DOT_THRESHOLD:
            raise GeometryValidationError(
                f"{context} relaxation mode={mode!r} with 2D slab cell mask "
                f"requires slab normal aligned with z (|n_z|={abs(float(n_hat[2])):.3f} "
                f"<= {FRAME_REF_ALIGNMENT_DOT_THRESHOLD})"
            )
        cell_mask = np.array(_SLAB_2D_CELL_VOIGT_MASK, dtype=int)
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
        relaxed.set_constraint(copy.deepcopy(caller_constraints))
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


def _prepare_relaxation_dispatch(
    atoms_list: Sequence[Atoms],
    calculator: Any,
    *,
    mode: SLAB_RELAXATION_MODE,
    optimizer_name: SLAB_RELAXATION_OPTIMIZER,
    fmax: float,
    steps: int,
    config: AdsorptionConfig | None,
    context: str,
    material_type: str | None,
) -> tuple[Any, bool]:
    """Validate relaxation settings/PBC, upgrade stress calculator, and pick backend."""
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
    _validate_relax_pbc(atoms_list, mode, context, material_type=material_type)
    calculator = _ensure_stress_calculator(calculator, mode=mode, config=config)
    use_ts = _can_relax_with_torchsim(
        atoms_list, calculator, mode=mode, material_type=material_type
    )
    return calculator, use_ts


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
    material_type: str | None = None,
) -> Atoms:
    """Relax a slab using the selected mode and optimizer preset."""
    if mode == "none":
        return atoms
    calculator, use_ts = _prepare_relaxation_dispatch(
        [atoms],
        calculator,
        mode=mode,
        optimizer_name=optimizer_name,
        fmax=fmax,
        steps=steps,
        config=config,
        context=context,
        material_type=material_type,
    )
    _warn_if_all_atoms_frozen_for_ionic(atoms, mode=mode, context=context)
    if use_ts:
        [ts_relaxed] = _relax_structures_with_torchsim(
            [atoms],
            calculator,
            mode=mode,
            optimizer_name=optimizer_name,
            fmax=fmax,
            steps=steps,
            config=config,
            context=context,
            material_type=material_type,
        )
        if ts_relaxed is None:
            raise OptimizationError(
                f"{context} relaxation produced non-finite energy or forces "
                f"in mode={mode!r}"
            )
        return ts_relaxed

    return _relax_slab_ase_single(
        atoms,
        calculator,
        mode=mode,
        optimizer_name=optimizer_name,
        fmax=fmax,
        steps=steps,
        context=context,
        material_type=material_type,
    )


def _raise_ranking_failure(
    message: str, ranking_failure: BaseException | None
) -> NoReturn:
    """Raise :class:`GeometryValidationError`, chaining *ranking_failure* if set."""
    if ranking_failure is not None:
        raise GeometryValidationError(
            f"{message}: {ranking_failure}"
        ) from ranking_failure
    raise GeometryValidationError(message)


def _score_variants_batched(
    variants: list[Atoms],
    ts_model: Any,
    *,
    config: AdsorptionConfig | None,
    context: str,
    material_type: str | None = None,
) -> tuple[float, Atoms | None, BaseException | None, bool]:
    """Score *variants* via one TorchSim static batch."""
    # Lazy: importing metalsurfer.optimization pulls torch via _deps.
    from ..optimization import batch_static

    work_variants = [
        prepare_atoms_for_calculator(v, context=context, material_type=material_type)
        for v in variants
    ]
    try:
        results = batch_static(
            work_variants,
            ts_model,
            config=config,
            require_energy=False,
            require_finite_energy=False,
        )
    except (OptimizationError, DependencyMissingError, GeometryValidationError):
        raise
    except (RuntimeError, OSError) as exc:
        logger.warning("Batched %s scoring failed: %s", context.lower(), exc)
        return float("inf"), None, exc, False

    best_energy = float("inf")
    best_atoms: Atoms | None = None
    for v, (energy, _forces) in enumerate(results):
        if not np.isfinite(energy):
            logger.warning("%s %d failed: non-finite energy %s", context, v, energy)
            continue
        if energy < best_energy:
            best_energy = float(energy)
            best_atoms = variants[v].copy()
    if best_atoms is None:
        return (
            best_energy,
            None,
            ValueError(f"all {len(variants)} variants returned non-finite energy"),
            True,
        )
    return best_energy, best_atoms, None, True


def _rank_alloy_variants(
    variants: list[Atoms],
    *,
    calculator,
    config: AdsorptionConfig | None = None,
    context: str = "Variant",
    material_type: str | None = None,
) -> tuple[float, Atoms | None, BaseException | None]:
    """Pick the lowest-energy variant; batch via TorchSim when available."""
    if (
        calculator is not None
        and variants
        and all(
            _has_valid_cached_energy(v, allow_slab_pbc_flip=True, calculator=calculator)
            for v in variants
        )
    ):
        best_var = min(variants, key=lambda v: float(v.calc.results["energy"]))
        assert best_var.calc is not None
        copied = best_var.copy()
        copied.calc = best_var.calc
        return float(best_var.calc.results["energy"]), copied, None

    best_energy = float("inf")
    best_atoms: Atoms | None = None
    ranking_failure: BaseException | None = None
    ts_model = getattr(calculator, "_model", None) if calculator is not None else None
    if ts_model is not None and variants:
        best_energy, best_atoms, ranking_failure, batched_completed = (
            _score_variants_batched(
                variants,
                ts_model,
                config=config,
                context=context,
                material_type=material_type,
            )
        )
        if best_atoms is not None or batched_completed:
            return best_energy, best_atoms, ranking_failure

    for v, variant in enumerate(variants):
        best_energy, best_atoms, err = _consider_variant(
            variant,
            calculator=calculator,
            best_energy=best_energy,
            best_atoms=best_atoms,
            context=f"{context} {v}",
            material_type=material_type,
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

    Normalizes periodic boundary conditions via :func:`material_aware_pbc`.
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
    resolved_mode, opt_name, fmax, steps = _resolve_slab_relaxation_settings(
        config,
        relaxation_mode=relaxation_mode,
        relaxation_optimizer=relaxation_optimizer,
        relaxation_fmax=relaxation_fmax,
        relaxation_steps=relaxation_steps,
    )

    if seed is None:
        seed = config.seed

    base = slab.atoms.copy()
    base.set_pbc(material_aware_pbc(slab.material_type))
    host_indices = [
        i for i, s in enumerate(base.get_chemical_symbols()) if s == host_symbol
    ]
    n_replace = _round_half_up(len(host_indices) * guest_fraction)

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

    if enforce_top_layer_fraction:
        tol = (
            top_layer_tolerance
            if top_layer_tolerance is not None
            else config.top_layer_tolerance
        )
        _check_positive("top_layer_tolerance", tol)
        top_set = set(
            identify_relaxable_surface_indices(
                base, material_type=slab.material_type, tolerance=float(tol)
            )
        )
        top_host = [idx for idx in host_indices if idx in top_set]
        sub_host = [idx for idx in host_indices if idx not in top_set]
        n_top = min(
            _round_half_up(len(top_host) * guest_fraction), n_replace, len(top_host)
        )
        n_sub = min(n_replace - n_top, len(sub_host))
        pools = [(p, k) for p, k in ((top_host, n_top), (sub_host, n_sub)) if k > 0]
    else:
        pools = [(host_indices, n_replace)]
    logger.info(
        "substitute_alloy: substituting %d/%d %s atoms with %s "
        "(requested %.1f%%, achieved %.1f%%)",
        n_replace,
        len(host_indices),
        host_symbol,
        guest_symbol,
        100.0 * guest_fraction,
        100.0 * n_replace / len(host_indices),
    )

    rng = np.random.RandomState(seed)
    variants: list[Atoms] = []
    seen_subsets: set[frozenset[int]] = set()
    max_unique = math.prod(math.comb(len(pool), k) for pool, k in pools)
    target_variants = min(1 if calculator is None else n_variants, max_unique)
    for _ in range(target_variants):
        replace_idx = np.empty(0, dtype=int)
        subset_key: frozenset[int] = frozenset()
        for _ in range(_VARIANT_DEDUP_MAX_ATTEMPTS):
            replace_idx = np.concatenate(
                [rng.choice(pool, size=k, replace=False) for pool, k in pools]
            ).astype(int)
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
        variants,
        calculator=calculator,
        config=config,
        material_type=slab.material_type,
    )
    if best_atoms is None:
        _raise_ranking_failure(
            "Failed to generate any valid alloy slab variants", ranking_failure
        )

    if relax and resolved_mode != "none" and calculator is not None:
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
            material_type=slab.material_type,
        )
        try:
            if _has_valid_cached_energy(best_atoms, allow_slab_pbc_flip=True):
                assert best_atoms.calc is not None
                post_energy = float(best_atoms.calc.results["energy"])
            else:
                work_post = prepare_atoms_for_calculator(
                    best_atoms,
                    context="substitute_alloy",
                    error_cls=OptimizationError,
                    material_type=slab.material_type,
                )
                work_post.calc = calculator
                post_energy = float(work_post.get_potential_energy())
            if not math.isfinite(post_energy):
                raise OptimizationError(
                    f"substitute_alloy produced non-finite post-relax energy: {post_energy}"
                )
            logger.info("Post-relax slab energy: %.4f eV", post_energy)
        except (OptimizationError, DependencyMissingError, GeometryValidationError):
            raise
        except (RuntimeError, ValueError) as exc:
            raise OptimizationError(f"Alloy slab relaxation failed: {exc}") from exc

    stem = _reference_slab_stem(
        "alloy", host=host_symbol, guest=guest_symbol, fraction=guest_fraction
    )
    _save_reference_slab_artifacts(
        best_atoms,
        results_dir=results_dir,
        stem=stem,
        write_vasp=config.write_vasp_inputs,
    )
    logger.info("Saved alloy slab (%s) to %s", stem, results_dir)

    return Substrate(best_atoms, material_type=slab.material_type)


# ---------------------------------------------------------------------------
# Adatom deposition
# ---------------------------------------------------------------------------


def _relax_variant_batch(
    candidate_variants: list[Atoms],
    *,
    calculator: Any,
    mode: SLAB_RELAXATION_MODE,
    optimizer_name: SLAB_RELAXATION_OPTIMIZER,
    fmax: float,
    steps: int,
    config: AdsorptionConfig,
    context: str,
    material_type: str | None = None,
) -> tuple[list[Atoms], Any]:
    """Relax candidate slab variants via TorchSim batch or ASE fallback."""
    if not candidate_variants or calculator is None or mode == "none":
        return list(candidate_variants), calculator
    calculator, use_ts = _prepare_relaxation_dispatch(
        candidate_variants,
        calculator,
        mode=mode,
        optimizer_name=optimizer_name,
        fmax=fmax,
        steps=steps,
        config=config,
        context=context,
        material_type=material_type,
    )
    relaxed_variants: list[Atoms] = []
    if use_ts:
        for v, variant in enumerate(candidate_variants):
            _warn_if_all_atoms_frozen_for_ionic(
                variant, mode=mode, context=f"{context} variant {v}"
            )
        batched = _relax_structures_with_torchsim(
            candidate_variants,
            calculator,
            mode=mode,
            optimizer_name=optimizer_name,
            fmax=fmax,
            steps=steps,
            config=config,
            context=context,
            material_type=material_type,
        )
        for v, item in enumerate(batched):
            if item is None:
                logger.warning(
                    "%s variant %d produced non-finite energy/forces; skipping",
                    context,
                    v,
                )
                continue
            relaxed_variants.append(item)
        if not relaxed_variants:
            raise OptimizationError(
                f"{context} relaxation failed for all {len(batched)} variants "
                f"in mode={mode!r}"
            )
        return relaxed_variants, calculator

    last_opt_err: OptimizationError | None = None
    for v, variant in enumerate(candidate_variants):
        try:
            relaxed_variants.append(
                _relax_slab_structure(
                    variant,
                    calculator,
                    mode=mode,
                    optimizer_name=optimizer_name,
                    fmax=fmax,
                    steps=steps,
                    config=config,
                    context=f"{context} variant {v}",
                    material_type=material_type,
                )
            )
        except OptimizationError as exc:
            logger.warning(
                "%s variant %d relaxation failed; skipping: %s",
                context,
                v,
                exc,
            )
            last_opt_err = exc
    if not relaxed_variants:
        raise OptimizationError(
            f"{context} relaxation failed for all "
            f"{len(candidate_variants)} variants in mode={mode!r}"
        ) from last_opt_err
    return relaxed_variants, calculator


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
    """Place *adatom_symbol* atoms at hollow or pore sites on *slab*.

    Normalizes periodic boundary conditions via :func:`material_aware_pbc`.
    Candidate hollow/pore sites come from the clustered unique-site catalog
    (same ``site_equivalence_tolerance`` path as molecular placement; not a
    separate hollow dedup). Wall-near placement height is
    ``site.xyz + site.normal * adsorption_height`` (normal-aware), while
    porous ``void`` / ``pore`` sites stay directly at ``site.xyz``.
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
        Height above wall-near surface sites in Å (ignored for porous void sites).
    min_adatom_separation
        Minimum distance between adatoms in Å.
    seed
        Random seed.
    results_dir
        Directory for output files.
    material_type
        Material type string; required for bare ``Atoms``.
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
    top_layer_tolerance
        Height tolerance for identifying the relaxable surface band in Å.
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
        zero_atoms = slab.atoms.copy()
        zero_atoms.set_pbc(material_aware_pbc(slab.material_type))
        frozen = apply_surface_constraints(
            zero_atoms,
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
    base.set_pbc(material_aware_pbc(slab.material_type))
    top_tol = (
        top_layer_tolerance
        if top_layer_tolerance is not None
        else config.top_layer_tolerance
    )

    if slab.material_type != "porous":
        top_indices = np.asarray(
            identify_relaxable_surface_indices(
                base,
                material_type=slab.material_type,
                tolerance=float(top_tol),
            ),
            dtype=int,
        )
        if len(top_indices) < _MIN_SURFACE_ATOMS_FOR_ADATOMS:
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

    n_cand = len(candidate_sites)
    n_place = _round_half_up(coverage_fraction * n_cand)
    if n_place == 0:
        raise ValueError(
            f"coverage_fraction={coverage_fraction} rounds to 0 adatoms for "
            f"{n_cand} candidate site(s); increase coverage_fraction or use "
            "coverage_fraction=0 for no deposition"
        )
    if min_adatom_separation is None:
        sym_r = _get_covalent_radius(adatom_symbol)
        if sym_r is None:
            raise GeometryValidationError(
                f"Unknown covalent radius for adatom symbol {adatom_symbol!r}; "
                "pass min_adatom_separation explicitly"
            )
        min_sep = 2.0 * float(sym_r)
    else:
        min_sep = float(min_adatom_separation)

    cell = np.asarray(base.get_cell(), dtype=float)
    pbc_arr = np.asarray(material_aware_pbc(slab.material_type), dtype=bool)
    cand_pos = np.array(
        [
            np.asarray(site.xyz, dtype=float)
            if site.kind == "void" or site.site_type == "pore"
            else site.xyz + float(adsorption_height) * unit_normal(site.normal)
            for site in candidate_sites
        ],
        dtype=float,
    )
    use_pbc = (
        pbc_arr
        if bool(np.any(pbc_arr)) and cell_has_volume(cell)
        else np.array([False, False, False], dtype=bool)
    )
    _, pair_dists = mic_pairwise_deltas_and_distances(cand_pos, cell, use_pbc)
    clashes = pair_dists < min_sep

    rng = np.random.RandomState(seed)
    candidate_variants: list[Atoms] = []
    variant_counts: list[int] = []
    seen_subsets: set[frozenset[int]] = set()
    for _ in range(1 if calculator is None else n_variants):
        best_indices: list[int] = []
        best_is_new = False
        for _ in range(_VARIANT_DEDUP_MAX_ATTEMPTS):
            chosen: list[int] = []
            for raw_i in rng.permutation(n_cand):
                i_int = int(raw_i)
                if any(bool(clashes[i_int, prev]) for prev in chosen):
                    continue
                chosen.append(i_int)
                if len(chosen) >= n_place:
                    break
            is_new = frozenset(chosen) not in seen_subsets
            if (len(chosen), is_new) > (len(best_indices), best_is_new):
                best_indices = chosen
                best_is_new = is_new
            if len(chosen) >= n_place and is_new:
                break
        best_key = frozenset(best_indices)
        if best_key in seen_subsets and candidate_variants:
            continue
        seen_subsets.add(best_key)
        n_accepted = len(best_indices)
        if n_accepted < n_place:
            logger.warning(
                "deposit_adatoms: placed %d/%d candidate sites (%.1f%%) due to "
                "min_adatom_separation=%.2f A clashes (target %d from requested "
                "%.1f%%); continuing with the achievable count",
                n_accepted,
                n_cand,
                100.0 * n_accepted / n_cand,
                min_sep,
                n_place,
                100.0 * coverage_fraction,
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

    max_accepted = max(variant_counts)
    if len(set(variant_counts)) > 1:
        candidate_variants = [
            var
            for var, cnt in zip(candidate_variants, variant_counts, strict=True)
            if cnt == max_accepted
        ]
    logger.info(
        "deposit_adatoms: placing %d/%d %s adatoms (%.1f%% achieved; target %d "
        "from requested %.1f%%)",
        max_accepted,
        n_cand,
        adatom_symbol,
        100.0 * max_accepted / n_cand,
        n_place,
        100.0 * coverage_fraction,
    )

    relaxed_variants, effective_calculator = _relax_variant_batch(
        candidate_variants,
        calculator=calculator,
        mode=mode,
        optimizer_name=opt_name,
        fmax=fmax,
        steps=steps,
        config=config,
        context="deposit_adatoms",
        material_type=slab.material_type,
    )

    best_energy, best_atoms, ranking_failure = _rank_alloy_variants(
        relaxed_variants,
        calculator=effective_calculator,
        config=config,
        context="Adatom variant",
        material_type=slab.material_type,
    )

    if best_atoms is None:
        _raise_ranking_failure(
            "Failed to generate any valid adatom-deposited slab", ranking_failure
        )

    # Preserve partial base FixAtoms (free top layers + new adatoms stay free);
    # freeze all atoms (including new adatoms) when the entire base slab was
    # frozen or had no FixAtoms.
    base_frozen = frozen_indices_from_constraints(base)
    if not (0 < len(base_frozen) < len(base)):
        best_atoms = apply_surface_constraints(
            best_atoms,
            material_type=slab.material_type,
        )
    _save_reference_slab_artifacts(
        best_atoms,
        results_dir=results_dir,
        stem=_reference_slab_stem(
            "adatom", symbol=adatom_symbol, fraction=coverage_fraction
        ),
        write_vasp=config.write_vasp_inputs,
    )
    n_placed = len(best_atoms) - len(base)
    detail = (
        f": E={best_energy:.4f} eV"
        if np.isfinite(best_energy)
        else " without energy ranking"
    )
    logger.info(
        "Created adatom-deposited slab (%s, %d/%d sites = %.1f%% achieved; "
        "target %d from requested %.1f%%)%s",
        adatom_symbol,
        n_placed,
        n_cand,
        100.0 * n_placed / n_cand,
        n_place,
        100.0 * coverage_fraction,
        detail,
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


def _minimum_repeats(
    cell: np.ndarray,
    molecule_diameter: float,
    min_separation: float,
    material_type: str,
) -> tuple[int, int, int]:
    """Minimal ``(nx, ny, nz)`` repeats for 2D slabs (``nz=1``) or 3D porous cells."""
    required = _check_non_negative(
        "molecule_diameter", molecule_diameter
    ) + _check_non_negative("min_separation", min_separation)
    is_porous = material_type == "porous"
    if is_porous:
        if not cell_has_volume(cell):
            raise GeometryValidationError(
                "3D porous cell is degenerate or zero-volume; cannot compute supercell"
            )
        basis = cell
        deg_msg = (
            "3D cell reciprocal plane spacings are degenerate; cannot compute supercell"
        )
    else:
        basis = np.asarray(cell[:2], dtype=float)
        if (
            float(np.linalg.norm(basis[0])) <= SURFACE_CELL_GEOM_DET_EPS
            or float(np.linalg.norm(basis[1])) <= SURFACE_CELL_GEOM_DET_EPS
        ):
            raise GeometryValidationError(
                "2D cell vectors are degenerate or zero-length"
            )
        deg_msg = "Cell perpendicular heights are degenerate; cannot compute minimum supercell"
    spacings = reciprocal_plane_spacings(basis)
    if np.any(~np.isfinite(spacings)) or np.any(spacings <= SURFACE_CELL_GEOM_DET_EPS):
        raise GeometryValidationError(deg_msg)
    reps = np.maximum(1, np.ceil(required / spacings)).astype(int).tolist()
    if is_porous:
        return (int(reps[0]), int(reps[1]), int(reps[2]))
    return (int(reps[0]), int(reps[1]), 1)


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
    nx, ny, _ = _minimum_repeats(cell, molecule_diameter, min_separation, "slab")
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
    repeats = _minimum_repeats(cell, diameter, min_separation, substrate.material_type)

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
