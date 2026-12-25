"""Orchestration helpers for campaign-ready substrate preparation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import ase.io
import numpy as np
from ase import Atoms

from .._numeric_defaults import DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS
from ..config import (
    SLAB_RELAXATION_MODE,
    SLAB_RELAXATION_OPTIMIZER,
    AdsorptionConfig,
    _check_in_range,
    _check_positive,
    validate_site_generator_for_material,
)
from ..exceptions import GeometryValidationError
from ..placement._material import material_aware_pbc, validate_material_type
from ._surfaces import (
    Substrate,
    _reference_slab_stem,
    _relax_slab_structure,
    _resolve_slab_relaxation_settings,
    _save_reference_slab_artifacts,
    apply_surface_constraints,
    auto_resize_substrate_for_molecule,
    coerce_substrate,
    create_slab_from_atoms,
    create_slab_from_bulk,
    deposit_adatoms,
    ensure_slab_z_alignment,
    substitute_alloy,
    validate_substrate,
    validate_substrate_conformer_sizing,
)

if TYPE_CHECKING:
    from ..optimization import TorchSimCalculator

__all__ = [
    "apply_material_pbc",
    "finalize_substrate",
    "prepare_substrate",
    "relax_substrate",
    "resize_substrate_for_molecule",
]


class _RelaxationKwargs(TypedDict):
    relaxation_mode: SLAB_RELAXATION_MODE | None
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None
    relaxation_fmax: float | None
    relaxation_steps: int | None


def _relaxation_kwargs(
    mode: SLAB_RELAXATION_MODE | None,
    optimizer: SLAB_RELAXATION_OPTIMIZER | None,
    fmax: float | None,
    steps: int | None,
) -> _RelaxationKwargs:
    return {
        "relaxation_mode": mode,
        "relaxation_optimizer": optimizer,
        "relaxation_fmax": fmax,
        "relaxation_steps": steps,
    }


def _matching_attached_calculator(
    source: Substrate | Atoms,
    config: AdsorptionConfig,
    *,
    require_stress: bool = False,
) -> TorchSimCalculator | None:
    atoms = source.atoms if isinstance(source, Substrate) else source
    calc = atoms.calc
    if calc is None:
        return None
    from .. import optimization

    if isinstance(calc, optimization.TorchSimCalculator) and calc.matches_setup(
        config.model_name,
        config.device,
        config.task_name,
        config.dispersion,
        require_stress=require_stress,
    ):
        return calc
    return None


def _anchor_atoms_bottom(atoms: Atoms) -> Atoms:
    """Translate *atoms* so the lowest atom sits at z = 0."""
    if len(atoms) == 0:
        raise GeometryValidationError("Substrate has no atoms")
    result = atoms.copy()
    z_min = float(np.min(result.get_positions()[:, 2]))
    if abs(z_min) > DEFAULT_BOTTOM_ANCHOR_TRANSLATE_EPS:
        result.translate((0.0, 0.0, -z_min))
    return result


def apply_material_pbc(atoms: Atoms, material_type: str) -> None:
    """Set ASE boundary conditions expected for *material_type*.

    Slabs use ``[True, True, False]``, porous frameworks ``[True, True, True]``,
    and nanoparticles ``[False, False, False]``. Uses the shared
    :func:`~metalsurfer.placement._material.material_aware_pbc` map.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    material_type
        Type of material.
    """
    atoms.set_pbc(material_aware_pbc(material_type))


def relax_substrate(
    substrate: Substrate | Atoms,
    calculator,
    config: AdsorptionConfig,
    *,
    material_type: str | None = None,
    relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    relaxation_fmax: float | None = None,
    relaxation_steps: int | None = None,
    context: str = "relax_substrate",
) -> Substrate:
    """Equilibrate a substrate with ASE using prep-time relaxation presets.

    Knobs mirror :class:`~metalsurfer.AdsorptionConfig` ``slab_relaxation_*``
    fields. Explicit arguments override *config* when provided.

    After a non-``none`` relaxation, ``finalized`` is cleared because geometry
    changed; call :func:`finalize_substrate` again before campaign APIs.

    Parameters
    ----------
    substrate
        Substrate as :class:`Substrate` or ASE Atoms.
    calculator
        ASE calculator for relaxation.
    config
        Adsorption configuration.
    material_type
        Required for bare Atoms; must match an existing Substrate.
    relaxation_mode
        Override relaxation mode from *config*.
    relaxation_optimizer
        Override optimizer from *config*.
    relaxation_fmax
        Override force convergence from *config*.
    relaxation_steps
        Override step limit from *config*.
    context
        Label for logging.
    """
    container = coerce_substrate(substrate, material_type=material_type, copy=True)
    mode, opt_name, fmax, steps = _resolve_slab_relaxation_settings(
        config,
        relaxation_mode=relaxation_mode,
        relaxation_optimizer=relaxation_optimizer,
        relaxation_fmax=relaxation_fmax,
        relaxation_steps=relaxation_steps,
    )
    if mode == "none":
        return container
    container.atoms = _relax_slab_structure(
        container.atoms,
        calculator,
        mode=mode,
        optimizer_name=opt_name,
        fmax=fmax,
        steps=steps,
        config=config,
        context=context,
    )
    container.finalized = False
    return container


def finalize_substrate(
    substrate: Substrate | Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str | None = None,
    conformers: list[Atoms] | None = None,
    align: bool | None = None,
    require_bottom_anchor: bool | None = None,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float | None = None,
) -> Substrate:
    """Apply PBC, freeze constraints, and validate a substrate for campaign APIs.

    Freeze policy is written to ASE ``FixAtoms`` via
    :func:`~metalsurfer.surface_prep.apply_surface_constraints`. Campaign APIs
    read those constraints only.

    When ``relax_top_layer=True``, *material_type* chooses which atoms stay free.

    This is the last step of substrate preparation. It does **not** build slabs
    from bulk, resize in-plane cells, or deposit adatoms — use
    :func:`prepare_substrate` or the lower-level helpers first, then call this
    after custom modification steps when needed.

    Parameters
    ----------
    substrate
        Substrate as :class:`Substrate` or ASE Atoms. When *material_type* is
        omitted, a :class:`Substrate` contributes its own ``material_type``.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``. Required for bare
        Atoms; must match an existing Substrate.
    conformers
        Optional list of conformers for validation.
    align
        Whether to align the slab along z.
    require_bottom_anchor
        Require the bottom atom at z = 0.
    relax_top_layer
        Leave the top layer free during placement relaxation.
    freeze_symbols
        Chemical symbols to freeze.
    top_layer_tolerance
        Height tolerance for the top layer in Å. When ``None``, uses
        :attr:`~metalsurfer.AdsorptionConfig.top_layer_tolerance`.
    """
    if material_type is None:
        if isinstance(substrate, Substrate):
            material_type = substrate.material_type
        elif isinstance(substrate, Atoms):
            raise ValueError(
                "material_type is required when finalizing ase.Atoms "
                "('slab', 'nanoparticle', or 'porous')"
            )
    container = coerce_substrate(substrate, material_type=material_type, copy=True)
    material_type = container.material_type
    validate_site_generator_for_material(config.site_generator, material_type)
    should_align = align if align is not None else material_type == "slab"
    check_bottom_anchor = (
        should_align if require_bottom_anchor is None else require_bottom_anchor
    )
    if material_type == "slab" and should_align:
        container.atoms = ensure_slab_z_alignment(container.atoms)
    apply_material_pbc(container.atoms, material_type)
    if top_layer_tolerance is not None:
        _check_positive("top_layer_tolerance", top_layer_tolerance)
    tol = (
        float(top_layer_tolerance)
        if top_layer_tolerance is not None
        else float(config.top_layer_tolerance)
    )
    explicit_policy = (
        relax_top_layer or bool(freeze_symbols) or (top_layer_tolerance is not None)
    )
    if explicit_policy or not container.atoms.constraints:
        container.atoms = apply_surface_constraints(
            container.atoms,
            relax_top_layer=relax_top_layer,
            freeze_symbols=freeze_symbols,
            top_layer_tolerance=tol,
            material_type=material_type,
        )
    validate_substrate(
        container.atoms,
        material_type=material_type,
        config=config,
        conformers=conformers,
        require_bottom_anchor=check_bottom_anchor,
    )
    container.finalized = True
    return container


def prepare_substrate(
    *,
    bulk_id: str | None = None,
    miller_indices: tuple[int, int, int] | None = None,
    supercell: tuple[int, int, int] | None = None,
    slab_file: str | None = None,
    slab: Substrate | Atoms | None = None,
    results_dir: str = "results_manual",
    alloy_host: str | None = None,
    alloy_guest: str | None = None,
    alloy_fraction: float = 0.0,
    enforce_top_layer_fraction: bool = False,
    adatom_symbol: str | None = None,
    adatom_coverage: float = 0.0,
    material_type: str,
    config: AdsorptionConfig,
    align: bool | None = None,
    slab_relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    slab_relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    slab_relaxation_fmax: float | None = None,
    slab_relaxation_steps: int | None = None,
    adatom_relaxation_mode: SLAB_RELAXATION_MODE | None = None,
    adatom_relaxation_optimizer: SLAB_RELAXATION_OPTIMIZER | None = None,
    adatom_relaxation_fmax: float | None = None,
    adatom_relaxation_steps: int | None = None,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float | None = None,
) -> Substrate:
    """Build or load a substrate, optionally modify it, and finalize for campaigns.

    By default, equilibrates substrate **ionic positions** with ASE/MLIP
    (``slab_relaxation_mode="ionic_only"`` on *config*) and attaches ASE
    ``FixAtoms`` for adsorption (default ``relax_top_layer=False``: freeze every
    substrate atom during placement relaxation). Campaign APIs read those
    constraints from the returned substrate only.

    Returns a campaign-ready substrate with material-appropriate PBC, validation
    passed, and an optimized reference geometry for ``E(slab)``.

    Provide exactly one of *bulk_id*, *slab_file*, or *slab* to supply the
    starting structure. When *slab* is given, bulk/file loading is skipped and
    only alloy/adatom modification steps are applied before finalization.

    Set ``slab_relaxation_mode="none"`` to skip prep equilibration (experimental
    geometries only). Set ``relax_top_layer=True`` to leave the exposed surface
    free during placement optimization (behaviour depends on
    *material_type*; see
    :func:`~metalsurfer.surface_prep.identify_relaxable_surface_indices`). Attach custom ASE
    constraints yourself when you need finer control than this shortcut.

    Prep-time relaxation knobs mirror :class:`~metalsurfer.AdsorptionConfig`
    ``slab_relaxation_*`` fields. Explicit ``slab_relaxation_*`` and
    ``adatom_relaxation_*`` arguments override *config* for each stage.

    MLIP model and device come from *config* (``model_name``, ``device``).

    Parameters
    ----------
    bulk_id
        Material identifier for bulk creation.
    miller_indices
        Miller indices for cleavage.
    supercell
        Supercell dimensions.
    slab_file
        Path to a structure file.
    slab
        Existing substrate structure.
    results_dir
        Directory for output files.
    alloy_host
        Host element for alloying.
    alloy_guest
        Guest element for alloying.
    alloy_fraction
        Fraction of guest atoms.
    enforce_top_layer_fraction
        Enforce top-layer alloy concentration.
    adatom_symbol
        Symbol for deposited adatoms.
    adatom_coverage
        Adatom coverage fraction.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    config
        Adsorption configuration.
    align
        Whether to align the slab along z.
    slab_relaxation_mode
        Override relaxation mode for the slab stage.
    slab_relaxation_optimizer
        Override optimizer for the slab stage.
    slab_relaxation_fmax
        Override force convergence for the slab stage.
    slab_relaxation_steps
        Override step limit for the slab stage.
    adatom_relaxation_mode
        Override relaxation mode for the adatom stage.
    adatom_relaxation_optimizer
        Override optimizer for the adatom stage.
    adatom_relaxation_fmax
        Override force convergence for the adatom stage.
    adatom_relaxation_steps
        Override step limit for the adatom stage.
    relax_top_layer
        Leave the top layer free during placement relaxation.
    freeze_symbols
        Chemical symbols to freeze.
    top_layer_tolerance
        Height tolerance for the top layer in Å. When ``None``, uses
        :attr:`~metalsurfer.AdsorptionConfig.top_layer_tolerance`.
    """
    material_type = validate_material_type(material_type)
    validate_site_generator_for_material(config.site_generator, material_type)
    sources = [bulk_id is not None, slab_file is not None, slab is not None]
    if sum(sources) != 1:
        raise ValueError(
            "Exactly one of 'bulk_id', 'slab_file', or 'slab' must be provided"
        )
    if bulk_id is None and (miller_indices is not None or supercell is not None):
        raise ValueError(
            "'miller_indices' and 'supercell' are only valid with 'bulk_id'"
        )

    should_align = align if align is not None else material_type == "slab"
    from_loaded = slab is not None or slab_file is not None

    slab_relax = _relaxation_kwargs(
        slab_relaxation_mode,
        slab_relaxation_optimizer,
        slab_relaxation_fmax,
        slab_relaxation_steps,
    )
    adatom_relax = _relaxation_kwargs(
        adatom_relaxation_mode,
        adatom_relaxation_optimizer,
        adatom_relaxation_fmax,
        adatom_relaxation_steps,
    )

    slab_relax_mode, _, _, _ = _resolve_slab_relaxation_settings(config, **slab_relax)
    adatom_relax_mode, _, _, _ = _resolve_slab_relaxation_settings(
        config, **adatom_relax
    )
    _check_in_range("alloy_fraction", alloy_fraction, 0.0, 1.0)
    _check_in_range("adatom_coverage", adatom_coverage, 0.0, 1.0)
    if top_layer_tolerance is not None:
        _check_positive("top_layer_tolerance", top_layer_tolerance)
    if alloy_fraction > 0.0 and not alloy_guest:
        raise ValueError("alloy_guest must be provided when alloy_fraction > 0")
    if adatom_coverage > 0.0 and not adatom_symbol:
        raise ValueError("adatom_symbol must be provided when adatom_coverage > 0")
    has_alloy = alloy_fraction > 0.0
    has_adatoms = adatom_coverage > 0.0
    needs_calculator = has_alloy or has_adatoms or slab_relax_mode != "none"
    needs_stress = (slab_relax_mode in ("cell_only", "full")) or (
        has_adatoms and adatom_relax_mode in ("cell_only", "full")
    )
    if needs_stress and material_type == "nanoparticle":
        raise ValueError(
            "prepare_substrate relaxation mode 'cell_only'/'full' is not supported on "
            "non-periodic (0D nanoparticle) structures; use 'ionic_only' or 'none'"
        )

    calculator = (
        _matching_attached_calculator(slab, config, require_stress=needs_stress)
        if slab is not None
        else None
    )
    if needs_calculator and calculator is None:
        from .. import optimization

        calculator, _ = optimization.setup_single_model(
            config.model_name,
            config.device,
            task_name=config.task_name,
            dispersion=config.dispersion,
            compute_stress=needs_stress,
        )

    if slab is not None:
        slab_container = coerce_substrate(slab, material_type=material_type, copy=True)
        if material_type == "slab" and should_align:
            slab_container.atoms = ensure_slab_z_alignment(slab_container.atoms)
        apply_material_pbc(slab_container.atoms, material_type)
    elif slab_file is not None:
        slab_path = Path(slab_file)
        if not slab_path.is_file():
            raise FileNotFoundError(
                f"slab_file does not exist or is not a file: {slab_file!r}"
            )
        loaded = ase.io.read(
            str(slab_path),
            index=slice(0, 2),
            do_not_split_by_at_sign=True,
        )
        if isinstance(loaded, list):
            if len(loaded) != 1:
                raise ValueError(
                    f"slab_file must contain a single structure, got {len(loaded)}"
                )
            atoms = loaded[0]
        else:
            atoms = loaded
        if not isinstance(atoms, Atoms):
            raise TypeError(f"slab_file did not yield ASE Atoms, got {type(atoms)!r}")
        slab_container = create_slab_from_atoms(
            atoms,
            material_type=material_type,
            align=should_align,
        )
    else:
        assert bulk_id is not None
        slab_container = create_slab_from_bulk(
            bulk_id=bulk_id,
            miller_indices=(0, 0, 1) if miller_indices is None else miller_indices,
            supercell=(2, 2, 1) if supercell is None else supercell,
            results_dir=results_dir,
            calculator=calculator,
            material_type=material_type,
            config=config,
            **slab_relax,
        )
        # Clear any FairChem auto-attached partial FixAtoms so default
        # finalize_substrate applies the configured freeze policy instead of
        # treating them as caller-supplied constraints.
        slab_container.atoms.set_constraint()

    geometry_modified = False
    if from_loaded and slab_relax_mode != "none":
        slab_container = relax_substrate(
            slab_container,
            calculator,
            config,
            context="prepare_substrate",
            **slab_relax,
        )
        geometry_modified = True

    ref_stem: str | None = None if from_loaded else _reference_slab_stem("clean")
    if has_alloy:
        assert alloy_guest is not None
        host = alloy_host
        if host is None:
            unique_symbols = sorted(set(slab_container.atoms.get_chemical_symbols()))
            if len(unique_symbols) == 1:
                host = unique_symbols[0]
            else:
                raise ValueError(
                    "alloy_host must be set when the substrate has more than one "
                    f"element (found {unique_symbols}); cannot infer host symbol"
                )
        slab_container = substitute_alloy(
            slab_container,
            host_symbol=host,
            guest_symbol=alloy_guest,
            guest_fraction=alloy_fraction,
            calculator=calculator,
            relax=slab_relax_mode != "none",
            enforce_top_layer_fraction=enforce_top_layer_fraction,
            config=config,
            results_dir=results_dir,
            top_layer_tolerance=top_layer_tolerance,
            **slab_relax,
        )
        geometry_modified = True
        ref_stem = _reference_slab_stem(
            "alloy", host=host, guest=alloy_guest, fraction=alloy_fraction
        )

    if has_adatoms:
        assert adatom_symbol is not None
        slab_container = deposit_adatoms(
            slab_container,
            adatom_symbol=adatom_symbol,
            coverage_fraction=adatom_coverage,
            calculator=calculator,
            config=config,
            results_dir=results_dir,
            top_layer_tolerance=top_layer_tolerance,
            **adatom_relax,
        )
        geometry_modified = True
        ref_stem = _reference_slab_stem(
            "adatom", symbol=adatom_symbol, fraction=adatom_coverage
        )

    if material_type == "slab" and should_align and geometry_modified:
        slab_container.atoms = ensure_slab_z_alignment(slab_container.atoms)
    elif material_type == "nanoparticle" and align is not False:
        slab_container.atoms = _anchor_atoms_bottom(slab_container.atoms)

    finalized = finalize_substrate(
        slab_container,
        config,
        material_type=material_type,
        align=False,
        require_bottom_anchor=should_align,
        relax_top_layer=relax_top_layer,
        freeze_symbols=freeze_symbols,
        top_layer_tolerance=top_layer_tolerance,
    )
    if ref_stem is not None and (Path(results_dir) / f"{ref_stem}.xyz").is_file():
        _save_reference_slab_artifacts(
            finalized.atoms,
            results_dir=results_dir,
            stem=ref_stem,
            write_vasp=config.write_vasp_inputs,
        )
    if calculator is not None:
        # finalize copies atoms and drops calc; reattach for campaign reuse.
        finalized.atoms.calc = calculator
    return finalized


def resize_substrate_for_molecule(
    substrate: Substrate | Atoms,
    conformers: list[Atoms],
    config: AdsorptionConfig,
    *,
    material_type: str | None = None,
    relax_top_layer: bool = False,
    freeze_symbols: list[str] | None = None,
    top_layer_tolerance: float | None = None,
) -> Substrate:
    """Expand *substrate* in-plane when conformers require larger image separation.

    Re-applies material PBC and freeze constraints after resizing. Call after
    :func:`prepare_substrate` and conformer generation, before campaign APIs.

    Parameters
    ----------
    substrate
        Substrate as :class:`Substrate` or ASE Atoms.
    conformers
        List of conformer ASE Atoms.
    config
        Adsorption configuration.
    material_type
        Required for bare Atoms; must match an existing Substrate.
    relax_top_layer
        Leave the top layer free during placement relaxation.
    freeze_symbols
        Chemical symbols to freeze.
    top_layer_tolerance
        Height tolerance for the top layer in Å. When ``None``, uses
        :attr:`~metalsurfer.AdsorptionConfig.top_layer_tolerance`.
    """
    source_atoms = substrate.atoms if isinstance(substrate, Substrate) else substrate
    source_calc = source_atoms.calc
    explicit_policy = (
        relax_top_layer or bool(freeze_symbols) or (top_layer_tolerance is not None)
    )

    resized, was_resized = auto_resize_substrate_for_molecule(
        substrate,
        conformers,
        config.min_pbc_image_separation,
        material_type=material_type,
    )

    if (
        not was_resized
        and isinstance(substrate, Substrate)
        and substrate.finalized
        and not explicit_policy
    ):
        validate_substrate_conformer_sizing(
            resized.atoms,
            conformers=conformers,
            config=config,
            material_type=resized.material_type,
        )
        return resized

    finalized = finalize_substrate(
        resized,
        config,
        material_type=resized.material_type,
        conformers=conformers,
        align=False,
        relax_top_layer=relax_top_layer,
        freeze_symbols=freeze_symbols,
        top_layer_tolerance=top_layer_tolerance,
    )
    if source_calc is not None:
        finalized.atoms.calc = source_calc
    return finalized
