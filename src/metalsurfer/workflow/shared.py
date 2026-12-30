"""Shared workflow helpers used across screening modes."""

import csv
import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import primitive_neighbor_list

from .._logging import log_context, log_prefix_context
from .._messages import (
    could_not_generate_conformers,
    warn_skip_desorption_check,
)
from .._numeric_defaults import (
    DEFAULT_CAPACITY_PROBE_SPECS,
    K_B_EV_PER_K,
    MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
    STANDARD_PRESSURE_BAR,
)
from .._utils import cell_has_volume, require_unique_molecule_names
from ..config import (
    AdsorptionConfig,
    _coerce_float_sequence,
    resolved_bo_eval_budget,
)
from ..conformers import create_conformers_from_smiles
from ..exceptions import OptimizationError
from ..filters import (
    _adsorbate_surface_min_distance,
    _pbc_for_cell,
    count_adsorbate_connected_components,
    filter_results,
)
from ..io_results import _read_csv_or_none, _write_clean_xyz, _write_debug_site_overlays
from ..ml.schema import ComputationContext
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    PlacementDescriptor,
    ReferenceEnergies,
    ScreeningResult,
    saturation_molecule_label,
)
from ..optimization import (
    TorchSimCalculator,
    estimate_parallel_relaxation_capacity,
    optimize_adsorbate_slab_batched,
    setup_single_model,
)
from ..optimization._model import _device_key
from ..placement._material import (
    MATERIAL_PBC,
    calculator_pbc_for_atoms,
    material_aware_pbc,
    prepare_atoms_for_calculator,
)
from ..placement.generators import (
    enumerate_placement_specs,
    generate_placement_from_spec_with_reason,
    generate_placements_from_specs,
)
from ..placement.pose.context import _PoseBatchCache
from ..placement.site_context import SiteContext, site_context_for_sampling
from ..reporting import (
    ConformerFailure,
    FailureSummary,
    FilterFailure,
    OptimizationFailure,
    ReferenceFailure,
    ValidationFailure,
)
from ..result_paths import (
    ADSORPTION_ENERGIES_DETAILED_CSV,
    SATURATION_KEY_COLUMNS,
    SATURATION_SUMMARY_CSV,
    molecule_all_xyz_dir,
    results_dir_for,
    results_dir_or_manual,
    validate_safe_path_label,
)
from ..surface_prep import Substrate, accept_substrate_for_api, apply_material_pbc
from ..surface_prep._surfaces import validate_substrate_conformer_sizing
from ..surface_prep.freeze import (
    check_frozen_substrate_displacement,
    frozen_indices_from_constraints,
    log_substrate_freeze_policy,
)

logger = logging.getLogger(__name__)


def _dump_debug_sites_if_enabled(
    slab: Atoms,
    site_context: SiteContext,
    config: AdsorptionConfig,
    surface_type: str,
    *,
    step: int | None = None,
    molecule_label: str | None = None,
) -> None:
    """Write plugin/final site overlays when ``debug_write_sites`` is set."""
    if not config.debug_write_sites:
        return
    plugin_xyz = (
        np.asarray(site_context.plugin_vertices, dtype=float).reshape(-1, 3)
        if site_context.plugin_vertices is not None
        else np.empty((0, 3), dtype=float)
    )
    final_sites = site_context.clustered_sites or []
    final_xyz = (
        np.asarray([s.xyz for s in final_sites], dtype=float).reshape(-1, 3)
        if final_sites
        else np.empty((0, 3), dtype=float)
    )
    xyz_dir = results_dir_for(surface_type) / "xyz_structures"
    _write_debug_site_overlays(
        slab,
        plugin_xyz=plugin_xyz,
        final_xyz=final_xyz,
        xyz_dir=xyz_dir,
        step=step,
        molecule_label=molecule_label,
    )
    logger.info(
        "Wrote site debug XYZ (%d plugin, %d final) to %s",
        len(plugin_xyz),
        len(final_xyz),
        xyz_dir,
    )


def adsorption_ranking_energy(
    e_ads: float,
    activity: float,
    temperature: float,
    pressure: float,
    omega_shift: float = 0.0,
) -> float:
    """Ω = E_ads − k_B T ln(a · p / p°) − δ used for saturation ranking/stop."""
    return (
        float(e_ads)
        - K_B_EV_PER_K
        * float(temperature)
        * (
            math.log(float(activity))
            + math.log(float(pressure) / STANDARD_PRESSURE_BAR)
        )
        - float(omega_shift)
    )


def _resolve_per_molecule_floats(
    molecule_names: Sequence[str],
    values: float | Sequence[float] | None,
    *,
    field_name: str,
    default: float,
    allow_scalar: bool,
    require_positive: bool,
) -> dict[str, float]:
    """Resolve optional scalar or per-species finite floats keyed by molecule name."""
    coerced = _coerce_float_sequence(
        values,
        name=field_name,
        allow_scalar=allow_scalar,
        require_positive=require_positive,
        allow_ndarray=True,
        item_labels=molecule_names,
    )
    if coerced is None:
        return dict.fromkeys(molecule_names, default)
    if isinstance(coerced, float):
        return dict.fromkeys(molecule_names, coerced)
    return dict(zip(molecule_names, coerced, strict=True))


def resolve_saturation_omega_shifts(
    molecule_names: Sequence[str],
    omega_shifts: float | Sequence[float] | None,
) -> dict[str, float]:
    """Resolve scalar or per-species linear Ω shifts (eV) by molecule name."""
    return _resolve_per_molecule_floats(
        molecule_names,
        omega_shifts,
        field_name="saturation_omega_shift",
        default=0.0,
        allow_scalar=True,
        require_positive=False,
    )


def resolve_saturation_activities(
    molecule_names: Sequence[str],
    activities: Sequence[float] | None,
) -> dict[str, float]:
    """Zip molecule names to activities; ``None`` → all a_i = 1."""
    return _resolve_per_molecule_floats(
        molecule_names,
        activities,
        field_name="saturation_activities",
        default=1.0,
        allow_scalar=False,
        require_positive=True,
    )


def require_saturation_activity(
    molecule_name: str,
    activity_by_molecule: Mapping[str, float],
) -> float:
    """Return the activity for *molecule_name*, or raise a clear ``KeyError``."""
    try:
        return float(activity_by_molecule[molecule_name])
    except KeyError as exc:
        raise KeyError(
            f"missing saturation activity for molecule {molecule_name!r}"
        ) from exc


def require_saturation_omega_shift(
    molecule_name: str,
    omega_shift_by_molecule: Mapping[str, float] | None,
) -> float:
    """Return linear Ω shift (eV) for *molecule_name*, or ``0.0`` when unset."""
    if omega_shift_by_molecule is None:
        return 0.0
    try:
        return float(omega_shift_by_molecule[molecule_name])
    except KeyError as exc:
        raise KeyError(
            f"missing saturation omega shift for molecule {molecule_name!r}"
        ) from exc


def tuplet_ranking_energy(
    e_ads_tuplet: float,
    molecule_names: Sequence[str],
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> float:
    """Ω_tuplet = E_ads_tuplet − k_B T Σ ln(a_i p / p°) − Σ δ_i."""
    log_p_ratio = math.log(float(pressure) / STANDARD_PRESSURE_BAR)
    entropic = sum(
        math.log(require_saturation_activity(name, activity_by_molecule)) + log_p_ratio
        for name in molecule_names
    )
    linear_shift = (
        sum(
            require_saturation_omega_shift(name, omega_shift_by_molecule)
            for name in molecule_names
        )
        if omega_shift_by_molecule is not None
        else 0.0
    )
    return (
        float(e_ads_tuplet)
        - K_B_EV_PER_K * float(temperature) * entropic
        - linear_shift
    )


def result_ranking_energy(
    result: ScreeningResult,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> float:
    """Ω for a single :class:`ScreeningResult`."""
    activity = require_saturation_activity(result.molecule, activity_by_molecule)
    omega_shift = require_saturation_omega_shift(
        result.molecule, omega_shift_by_molecule
    )
    return adsorption_ranking_energy(
        result.energy_adsorption,
        activity,
        temperature,
        pressure,
        omega_shift=omega_shift,
    )


def omega_sort_key(
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> Callable[[ScreeningResult], tuple[float, int, str]]:
    """Deterministic sort key ``(Ω, placement_id, molecule)`` for screening results."""

    def key(result: ScreeningResult) -> tuple[float, int, str]:
        return (
            result_ranking_energy(
                result,
                activity_by_molecule,
                temperature,
                pressure,
                omega_shift_by_molecule=omega_shift_by_molecule,
            ),
            result.placement_id,
            result.molecule,
        )

    return key


def joint_config_ranking_energy(
    group: Sequence[ScreeningResult],
    *,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    omega_shift_by_molecule: Mapping[str, float] | None = None,
) -> float:
    """Ω (single unit) or Ω_tuplet (joint config) for ranking commits.

    Joint rows store per-molecule ``energy_adsorption``; the tuplet total is
    ``n * energy_adsorption``. Missing activities raise the same clear
    ``KeyError`` as :func:`require_saturation_activity`.
    """
    if not group:
        return 0.0
    return tuplet_ranking_energy(
        sum(float(row.energy_adsorption) for row in group),
        [row.molecule for row in group],
        activity_by_molecule,
        temperature,
        pressure,
        omega_shift_by_molecule=omega_shift_by_molecule,
    )


@dataclass
class PlacementFailureEvent:
    """Structured explanation for a failed placement candidate."""

    placement_id: int
    stage: str
    reason: str
    descriptor: PlacementDescriptor | None = None


@dataclass
class MoleculeScreenOutcome:
    """Typed return value for single-molecule screening workflows."""

    results: list[ScreeningResult]
    failure_summary: FailureSummary | None = None
    bo_memory: BOStepMemory | None = None
    transfer_info: BOTransferInfo | None = None


def _summarize_failure_events(
    events: list[PlacementFailureEvent],
    *,
    label: str,
) -> None:
    """Log compact failure summaries."""
    if not events:
        return
    counts = Counter(f"{e.stage}:{e.reason}" for e in events)
    summary = ", ".join(
        f"{k}={n}"
        for k, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )
    logger.warning("%s failures (%d): %s", label, len(events), summary)


def _failure_reason_counts(
    events: list[PlacementFailureEvent],
    *,
    stage: str | None = None,
) -> dict[str, int]:
    """Count failure events by reason, optionally filtered to one stage."""
    return dict(Counter(e.reason for e in events if stage is None or e.stage == stage))


def _prepare_atoms_for_calculator(
    atoms: Atoms,
    *,
    label: str,
) -> None:
    """Normalize PBC for UMA and enforce minimum perpendicular c-vector height."""
    prepare_atoms_for_calculator(
        atoms, context=label, error_cls=OptimizationError, copy=False
    )


def _compute_slab_energy(
    slab_atoms: Atoms,
    calculator,
    *,
    label: str,
) -> float:
    """Compute slab reference energy, reusing precomputed relaxation energy when valid."""
    slab_copy = slab_atoms.copy()
    is_periodic = bool(np.any(slab_copy.get_pbc()))
    had_stale_charge_spin = False
    if is_periodic:
        had_stale_charge_spin = (
            slab_atoms.info.get("charge") is not None
            or slab_atoms.info.get("spin") is not None
        )
        slab_copy.info.pop("charge", None)
        slab_copy.info.pop("spin", None)
    _prepare_atoms_for_calculator(slab_copy, label=label)
    prev_calc = slab_atoms.calc
    if (
        not had_stale_charge_spin
        and isinstance(prev_calc, TorchSimCalculator)
        and "energy" in prev_calc.results
        and (
            calculator is None
            or (
                isinstance(calculator, TorchSimCalculator)
                and prev_calc._model is not None
                and prev_calc._model is calculator._model
            )
        )
        and not prev_calc.check_state(slab_copy)
    ):
        return float(prev_calc.results["energy"])
    slab_copy.calc = calculator
    return float(slab_copy.get_potential_energy())


def _propagate_charge_and_spin(
    target: Atoms,
    slab: Atoms,
    *adsorbates: Atoms,
) -> None:
    """Propagate ``charge`` / ``spin`` metadata on non-PBC substrates only."""
    if np.any(slab.get_pbc()):
        target.info.pop("charge", None)
        target.info.pop("spin", None)
        return
    slab_q = slab.info.get("charge")
    ads_charges = [
        float(q) for ads in adsorbates if (q := ads.info.get("charge")) is not None
    ]
    if slab_q is not None or any(abs(q) > 0.0 for q in ads_charges):
        charges = ([float(slab_q)] if slab_q is not None else [0.0]) + ads_charges
        total = sum(charges)
        target.info["charge"] = (
            int(round(total)) if all(c.is_integer() for c in charges) else float(total)
        )
    slab_s = slab.info.get("spin")
    slab_has_spin = slab_s is not None and int(slab_s) > 0
    ads_spins = [
        int(s)
        for ads in adsorbates
        if (s := ads.info.get("spin")) is not None and int(s) > 0
    ]
    if slab_has_spin or any(s > 1 for s in ads_spins):
        spins = ([int(slab_s)] if slab_has_spin else [1]) + ads_spins
        # Combine spin multiplicities 2S+1 additively in unpaired electrons (2S = mult - 1).
        target.info["spin"] = 1 + sum(s - 1 for s in spins)


def _combine_slab_adsorbate(
    slab_atoms: Atoms,
    adsorbate: Atoms,
    calculator=None,
) -> Atoms:
    """Append *adsorbate* to a copy of *slab_atoms* at the calculator boundary."""
    combined = slab_atoms + adsorbate
    _propagate_charge_and_spin(combined, slab_atoms, adsorbate)
    combined.set_pbc(calculator_pbc_for_atoms(combined))
    if calculator is not None:
        combined.calc = calculator
    return combined


def _copy_with_material_pbc(atoms: Atoms, material_type: str) -> Atoms:
    """Copy *atoms* and apply the material PBC expected for stored results."""
    result_atoms = atoms.copy()
    result_atoms.calc = atoms.calc
    apply_material_pbc(result_atoms, material_type)
    return result_atoms


def _materialize_spec_placements(
    *,
    specs: list,
    conformers: list[Atoms],
    slab_atoms: Atoms,
    calculator,
    config: AdsorptionConfig,
    smiles: str,
    site_context: SiteContext | None,
    material_type: str,
    slab_for_sites: Atoms | None = None,
    materialization_cache: dict[int, tuple[Atoms, PlacementDescriptor]] | None = None,
    pose_cache: _PoseBatchCache | None = None,
) -> tuple[
    list[Atoms], list[int], list[PlacementDescriptor], list[PlacementFailureEvent]
]:
    """Build combined slab+adsorbate structures and track generation failures."""
    all_combined: list[Atoms] = []
    placement_ids: list[int] = []
    placement_descriptors: list[PlacementDescriptor] = []
    failures: list[PlacementFailureEvent] = []

    generated = generate_placements_from_specs(
        specs,
        conformers,
        slab_atoms,
        config,
        material_type=material_type,
        smiles=smiles,
        site_context=site_context,
        slab_for_sites=slab_for_sites,
        materialization_cache=materialization_cache,
        pose_cache=pose_cache,
    )
    for spec, (result, fail_reason) in zip(specs, generated, strict=True):
        if result is None:
            reason = (
                fail_reason if fail_reason is not None else "unknown_generation_failure"
            )
            failures.append(
                PlacementFailureEvent(
                    placement_id=spec.placement_index,
                    stage="generation",
                    reason=reason,
                    descriptor=None,
                )
            )
            continue
        adsorbate, descriptor = result
        combined = _combine_slab_adsorbate(slab_atoms, adsorbate, calculator)
        all_combined.append(combined)
        placement_ids.append(descriptor.placement_index)
        placement_descriptors.append(descriptor)

    return all_combined, placement_ids, placement_descriptors, failures


def _classify_relaxation_failure(
    *,
    n_attempted: int,
    n_initial: int,
    n_opt_failed: int,
    validation_failures: dict[str, int],
    all_topology: bool = False,
    n_topology_failures: int = 0,
) -> FailureSummary:
    """Classify an empty post-relaxation result set into a typed FailureSummary."""
    n_optimized = n_initial - n_opt_failed
    if n_opt_failed == n_initial:
        return OptimizationFailure(
            n_placements_attempted=n_attempted,
            n_initial_placements=n_initial,
            n_optimized=n_optimized,
            n_optimization_failed=n_opt_failed,
            validation_failures=validation_failures,
        )
    if all_topology:
        return FilterFailure(
            n_before_filter=n_topology_failures,
            n_after_filter=0,
        )
    return ValidationFailure(
        n_initial_placements=n_initial,
        n_optimized=n_optimized,
        n_optimization_failed=n_opt_failed,
        validation_failures=validation_failures,
    )


def _validate_geometry(
    atoms: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    frozen_indices: Sequence[int] | None = None,
) -> tuple[bool, str]:
    """Quick sanity checks on the optimised structure."""
    energy = atoms.get_potential_energy()
    if not np.isfinite(energy):
        return False, f"non-finite energy: {energy}"

    positions = atoms.get_positions()
    if not np.all(np.isfinite(positions)):
        return False, "non-finite atomic positions"
    if len(positions) >= 2:
        cell = np.asarray(atoms.get_cell(), dtype=float)
        pbc = _pbc_for_cell(material_type, cell)
        cutoff = float(config.min_interatomic_distance)
        # Cutoff neighbor query: any pair closer than *cutoff* (ASE uses
        # strictly-less-than) rejects. This covers adsorbate↔slab, slab↔slab,
        # and adsorbate↔adsorbate collapses, and honours the material PBC
        # (microperiodic wrap across x/y for slabs, none for nanoparticles).
        dists = primitive_neighbor_list(
            "d", pbc, cell, positions, cutoff=cutoff, self_interaction=False
        )
        if len(dists) > 0:
            min_dist = float(np.min(np.asarray(dists, dtype=float).ravel()))
            return False, f"atoms too close: {min_dist:.3f} A"

    forces = np.asarray(
        atoms.get_forces(apply_constraint=(frozen_indices is None)), dtype=float
    )
    raw_frozen = (
        frozen_indices
        if frozen_indices is not None
        else (frozen_indices_from_constraints(atoms) if atoms.constraints else ())
    )
    if raw_frozen:
        mask = np.ones(len(forces), dtype=bool)
        idx = np.asarray(list(raw_frozen), dtype=np.intp)
        mask[idx[(idx >= 0) & (idx < len(forces))]] = False
        checked_forces = forces[mask]
    else:
        checked_forces = forces

    if len(checked_forces):
        if not np.all(np.isfinite(checked_forces)):
            return False, "non-finite unfrozen forces"
        max_f = float(np.max(np.linalg.norm(checked_forces, axis=1)))
        if not np.isfinite(max_f) or max_f > config.max_force_convergence:
            return False, f"high unfrozen forces: {max_f:.3f} eV/A"

    return True, ""


def _validate_relaxed_structure_common(
    opt_atoms: Atoms,
    frozen_reference: Atoms,
    config: AdsorptionConfig,
    material_type: str,
    *,
    frozen_indices: list[int] | None = None,
) -> tuple[bool, str, str]:
    """Run shared frozen-drift and geometry checks; return ``(ok, kind, reason)``."""
    ok, reason = check_frozen_substrate_displacement(
        opt_atoms,
        frozen_reference,
        slab_size=len(frozen_reference),
    )
    if not ok:
        logger.warning("frozen substrate drift: %s", reason)
        return False, "frozen_drift", reason

    frozen_idx = (
        frozen_indices
        if frozen_indices is not None
        else frozen_indices_from_constraints(frozen_reference)
    )

    ok, reason = _validate_geometry(
        opt_atoms,
        config,
        material_type=material_type,
        frozen_indices=frozen_idx,
    )
    if not ok:
        logger.debug("geometry fail: %s", reason)
        return False, "geometry", reason

    if config.skip_desorption_check:
        warn_skip_desorption_check(logger)

    return True, "", ""


def _check_binding_distance(
    dist: float | None,
    config: AdsorptionConfig,
    *,
    unit_label: str | None = None,
) -> tuple[bool, str]:
    """Check one adsorbate-surface minimum distance against binding thresholds."""
    if dist is None:
        return False, "no adsorbate atoms"
    if not np.isfinite(dist):
        if unit_label is not None:
            return False, f"desorbed: non-finite distance for {unit_label}"
        return False, f"non-finite adsorption distance: {dist}"
    if not config.skip_desorption_check and dist > config.binding_distance_threshold:
        if unit_label is not None:
            return False, f"desorbed: {unit_label} ({dist:.2f} A)"
        return False, f"desorbed ({dist:.2f} A)"
    return True, ""


def _check_adsorption_energy_cap(
    e_ads: float,
    config: AdsorptionConfig,
    *,
    label: str = "E_ads",
) -> tuple[bool, str, str]:
    """Validate finiteness and upper energy cap for an adsorption energy."""
    if not np.isfinite(e_ads):
        return False, "geometry", f"non-finite {label}: {e_ads}"
    if e_ads > config.max_adsorption_energy:
        return False, "energy_cap", f"{label} too high: {e_ads:.4f} eV"
    return True, "", ""


def _validate_adsorption(
    atoms: Atoms,
    slab: Atoms,
    config: AdsorptionConfig,
    *,
    material_type: str,
    surface_prefix_atoms: int | None = None,
) -> tuple[bool, str, float | None]:
    min_d = _adsorbate_surface_min_distance(
        atoms,
        slab,
        material_type=material_type,
        surface_prefix_atoms=surface_prefix_atoms,
    )
    ok, reason = _check_binding_distance(min_d, config)
    if not ok:
        return False, reason, None if min_d is None or not np.isfinite(min_d) else min_d
    assert min_d is not None
    return True, "", float(min_d)


def _evaluate_optimized_candidate(
    *,
    opt_atoms: Atoms | None,
    placement_id: int,
    descriptor: PlacementDescriptor,
    molecule_name: str,
    slab_atoms: Atoms,
    config: AdsorptionConfig,
    E_slab: float,
    E_mol: float,
    material_type: str,
    base_slab_for_frozen: Atoms | None = None,
    surface_prefix_atoms: int | None = None,
    frozen_indices: list[int] | None = None,
) -> tuple[ScreeningResult | None, PlacementFailureEvent | None]:
    def _fail(stage: str, reason: str) -> tuple[None, PlacementFailureEvent]:
        return None, PlacementFailureEvent(placement_id, stage, reason, descriptor)

    if opt_atoms is None:
        return _fail("optimization", "optimizer_returned_none")
    frozen_reference = (
        base_slab_for_frozen if base_slab_for_frozen is not None else slab_atoms
    )
    ok, _kind, reason = _validate_relaxed_structure_common(
        opt_atoms,
        frozen_reference,
        config,
        material_type,
        frozen_indices=frozen_indices,
    )
    if not ok:
        return _fail("validation", reason)

    ok, reason, min_d = _validate_adsorption(
        opt_atoms,
        slab_atoms,
        config,
        material_type=material_type,
        surface_prefix_atoms=surface_prefix_atoms,
    )
    if not ok:
        logger.debug("adsorption fail: %s", reason)
        return _fail("validation", reason)

    e_adslab = float(opt_atoms.get_potential_energy())
    e_ads = e_adslab - E_slab - E_mol
    ok, stage, reason = _check_adsorption_energy_cap(e_ads, config, label="E_ads")
    if not ok:
        if stage == "energy_cap":
            logger.debug("%s", reason)
        return _fail("validation" if stage == "geometry" else stage, reason)

    assert min_d is not None
    result = ScreeningResult(
        molecule=molecule_name,
        placement_id=placement_id,
        energy_adslab=e_adslab,
        energy_slab=E_slab,
        energy_adsorbate=E_mol,
        energy_adsorption=e_ads,
        atoms=_copy_with_material_pbc(opt_atoms, material_type),
        slab_size=len(slab_atoms),
        distance=float(min_d),
        placement_descriptor=descriptor,
        converged=bool(opt_atoms.info.get("converged", True)),
    )
    return result, None


def _optimize_and_evaluate_placements(
    all_combined: list[Atoms],
    placement_ids: list[int],
    placement_descriptors: list[PlacementDescriptor],
    *,
    slab: Atoms,
    ts_model,
    config: AdsorptionConfig,
    material_type: str,
    energies: tuple[float, float],
    molecule_name: str,
    base_slab_for_frozen: Atoms | None = None,
    log_prefix: str = "",
    surface_prefix_atoms: int | None = None,
) -> tuple[list[ScreeningResult], list[PlacementFailureEvent], int]:
    """Optimize placements and return ``(results, failure_events, n_opt_failed)``."""
    e_slab, e_mol = energies
    with log_prefix_context(log_prefix):
        optimized = optimize_adsorbate_slab_batched(
            all_combined,
            slab,
            ts_model,
            config=config,
            base_slab_for_frozen=base_slab_for_frozen,
        )
        results: list[ScreeningResult] = []
        validation_failure_events: list[PlacementFailureEvent] = []
        n_optimization_failed = sum(1 for o in optimized if o is None)
        frozen_ref = base_slab_for_frozen if base_slab_for_frozen is not None else slab
        batch_frozen_idx = frozen_indices_from_constraints(frozen_ref)
        for opt_atoms, pid, descriptor in zip(
            optimized, placement_ids, placement_descriptors, strict=True
        ):
            with log_context(placement_id=pid):
                result, failure_event = _evaluate_optimized_candidate(
                    opt_atoms=opt_atoms,
                    placement_id=pid,
                    descriptor=descriptor,
                    molecule_name=molecule_name,
                    slab_atoms=slab,
                    config=config,
                    material_type=material_type,
                    E_slab=e_slab,
                    E_mol=e_mol,
                    base_slab_for_frozen=base_slab_for_frozen,
                    surface_prefix_atoms=surface_prefix_atoms,
                    frozen_indices=batch_frozen_idx,
                )
            if result is None:
                assert failure_event is not None
                validation_failure_events.append(failure_event)
                continue
            results.append(result)
        return results, validation_failure_events, n_optimization_failed


def _unique_relaxed_message(
    *,
    n_unique: int,
    n_collapsed: int,
    results: Sequence[ScreeningResult] | None = None,
) -> str:
    """Collapse line for structures that reached dedup, optionally with E_ads range."""
    n_relaxed = n_unique + n_collapsed
    msg = (
        f"relaxed {n_relaxed} → {n_unique} unique structures "
        f"(collapsed {n_collapsed} duplicates)"
    )
    if results:
        e_min = min(r.energy_adsorption for r in results)
        e_max = max(r.energy_adsorption for r in results)
        msg += f", E_ads [{e_min:.4f}, {e_max:.4f}] eV"
    return msg


def _adsorbate_unit_count_ok(
    atoms: Atoms,
    *,
    base_slab_len: int,
    expected_units: int,
    config: AdsorptionConfig,
    material_type: str,
) -> tuple[bool, str]:
    """Check that the adsorbate suffix has *expected_units* connected components."""
    if config.skip_topology_check:
        return True, ""
    n_comp = count_adsorbate_connected_components(
        atoms,
        base_slab_len,
        config.connectivity_multiplier,
        material_type=material_type,
    )
    if n_comp != expected_units:
        return (
            False,
            f"expected {expected_units} adsorbate units, "
            f"found {n_comp} connected fragments",
        )
    return True, ""


def _filter_adsorbate_unit_count(
    results: Sequence[ScreeningResult],
    *,
    base_slab_len: int,
    expected_units: int,
    config: AdsorptionConfig,
    material_type: str,
) -> list[ScreeningResult]:
    """Drop candidates whose adsorbate fragment count differs from *expected_units*."""
    if config.skip_topology_check:
        return list(results)
    kept: list[ScreeningResult] = []
    discarded = 0
    for entry in results:
        ok, reason = _adsorbate_unit_count_ok(
            entry.atoms,
            base_slab_len=base_slab_len,
            expected_units=expected_units,
            config=config,
            material_type=material_type,
        )
        if ok:
            kept.append(entry)
        else:
            discarded += 1
            logger.debug(
                "Saturation topology guard (pid=%s): %s",
                entry.placement_id,
                reason,
            )
    if discarded:
        logger.info(
            "Saturation topology guard: kept %d/%d candidates (%d rearranged)",
            len(kept),
            len(results),
            discarded,
        )
    return kept


def _finalize_and_format_screen_results(
    results: list[ScreeningResult],
    *,
    slab_atoms: Atoms,
    reference_smiles: str | None,
    config: AdsorptionConfig,
    material_type: str,
    surface_prefix_atoms: int | None = None,
    expected_adsorbate_units: int | None = None,
    permanent_slab_len: int | None = None,
    already_desorption_checked: bool = False,
    already_topology_checked: bool = False,
) -> tuple[list[ScreeningResult], float, FilterFailure | None, str]:
    """Filter/deduplicate results and format the uniqueness summary line."""
    t0 = time.perf_counter()
    n_before_filter = len(results)
    candidates = results
    if (
        expected_adsorbate_units is not None
        and not config.skip_topology_check
        and not already_topology_checked
    ):
        base_len = (
            len(slab_atoms) if permanent_slab_len is None else int(permanent_slab_len)
        )
        candidates = _filter_adsorbate_unit_count(
            results,
            base_slab_len=base_len,
            expected_units=expected_adsorbate_units,
            config=config,
            material_type=material_type,
        )
    duplicates: list[ScreeningResult] = []
    filtered = filter_results(
        candidates,
        slab=slab_atoms,
        reference_smiles=reference_smiles,
        config=config,
        material_type=material_type,
        duplicate_results_out=duplicates,
        surface_prefix_atoms=surface_prefix_atoms,
        already_desorption_checked=already_desorption_checked,
        already_topology_checked=already_topology_checked,
    )
    t_filtering = time.perf_counter() - t0
    filter_failure = (
        None
        if filtered
        else FilterFailure(n_before_filter=n_before_filter, n_after_filter=0)
    )
    uniqueness = _unique_relaxed_message(
        n_unique=len(filtered),
        n_collapsed=len(duplicates),
        results=filtered,
    )
    return filtered, t_filtering, filter_failure, uniqueness


@dataclass
class SubstrateRefState:
    """Resolved substrate references for placement and freeze policy."""

    slab_for_sites: Atoms
    effective_base_slab_for_frozen: Atoms | None


def prepare_substrate_for_screening(
    slab: Substrate,
    conformers: list[Atoms],
    base_slab_for_frozen: Atoms | None,
    config: AdsorptionConfig,
    *,
    base_slab_for_sites: Atoms | None = None,
) -> SubstrateRefState:
    """Resolve placement and freeze references without modifying the substrate.

    Parameters
    ----------
    slab
        Substrate container.
    conformers
        List of conformer geometries.
    base_slab_for_frozen
        Base slab for freeze constraints.
    config
        Adsorption configuration.
    base_slab_for_sites
        Optional site/occupancy prefix reference. When set, its length defines
        the substrate prefix for site enumeration; freeze still comes from
        *base_slab_for_frozen*. When omitted, *base_slab_for_frozen* keeps the
        historical dual role (site cut + freeze).
    """
    validate_substrate_conformer_sizing(
        slab,
        conformers=conformers,
        config=config,
    )
    site_ref = (
        base_slab_for_sites if base_slab_for_sites is not None else base_slab_for_frozen
    )
    slab_for_sites = _build_surface_reference_slab(
        slab.atoms,
        site_ref,
        material_type=slab.material_type,
    )
    effective_base_slab_for_frozen = (
        base_slab_for_frozen.copy() if base_slab_for_frozen is not None else None
    )
    freeze_ref = (
        effective_base_slab_for_frozen
        if effective_base_slab_for_frozen is not None
        else slab.atoms
    )
    log_substrate_freeze_policy(freeze_ref)
    return SubstrateRefState(
        slab_for_sites=slab_for_sites,
        effective_base_slab_for_frozen=effective_base_slab_for_frozen,
    )


def build_representative_relaxation_atoms(
    conformers: list[Atoms],
    slab_atoms: Atoms,
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    smiles: str,
    *,
    material_type: str,
    site_context: SiteContext | None,
    conformer_energies: list[float] | None = None,
) -> Atoms:
    """Build one slab+adsorbate geometry for GPU parallel-capacity probing.

    Parameters
    ----------
    conformers
        List of conformer geometries.
    slab_atoms
        Full slab atoms.
    slab_for_sites
        Substrate reference for site enumeration.
    config
        Adsorption configuration.
    smiles
        SMILES string of the molecule.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    site_context
        Resolved site context for sampling.
    conformer_energies
        Energies aligned with conformers (optional).
    """
    if not conformers:
        raise ValueError("conformers must not be empty")

    specs = enumerate_placement_specs(
        conformers,
        slab_for_sites,
        config,
        smiles,
        DEFAULT_CAPACITY_PROBE_SPECS,
        site_context=site_context,
        full_slab=slab_atoms,
        conformer_energies=conformer_energies,
        material_type=material_type,
    )
    for spec in specs:
        result, _ = generate_placement_from_spec_with_reason(
            spec,
            conformers,
            slab_atoms,
            config,
            smiles=smiles,
            site_context=site_context,
            slab_for_sites=slab_for_sites,
            material_type=material_type,
        )
        if result is not None:
            adsorbate, _ = result
            return _combine_slab_adsorbate(slab_atoms, adsorbate)

    largest = max(conformers, key=len)
    positions = largest.get_positions().copy()
    ads_com = np.mean(positions, axis=0)
    cell = np.asarray(slab_atoms.get_cell(), dtype=float)
    if material_type == "porous" and cell_has_volume(cell):
        target = np.array([0.5, 0.5, 0.5], dtype=float) @ cell
        positions += target - ads_com
    else:
        slab_pos = np.asarray(slab_atoms.get_positions(), dtype=float)
        slab_com = np.mean(slab_pos, axis=0)
        z_min = float(np.min(positions[:, 2]))
        slab_z_max = float(np.max(slab_pos[:, 2]))
        z_offset = (
            slab_z_max
            + max(
                float(config.min_initial_distance),
                MIN_INITIAL_DISTANCE_DEFAULT_ANGSTROM,
            )
            - z_min
        )
        positions[:, 0] += float(slab_com[0] - ads_com[0])
        positions[:, 1] += float(slab_com[1] - ads_com[1])
        positions[:, 2] += z_offset
    ads = largest.copy()
    ads.set_positions(positions)
    return _combine_slab_adsorbate(slab_atoms, ads)


def needs_workload_autotune(config: AdsorptionConfig, *, bo: bool) -> bool:
    """Return True when placement and/or BO batch sizes still need autotuning.

    Parameters
    ----------
    config
        Adsorption configuration.
    bo
        Whether Bayesian optimisation is enabled.
    """
    if bo:
        return config.bo.initial_random is None or config.bo.batch_size is None
    return config.num_placements is None


def resolve_workload_config(
    config: AdsorptionConfig,
    *,
    ts_model,
    representative_atoms: Atoms,
    frozen_indices: list[int],
    bo_enabled: bool,
) -> AdsorptionConfig:
    """Fill auto placement/BO batch fields from probed GPU parallel capacity.

    Parameters
    ----------
    config
        Adsorption configuration.
    ts_model
        TorchSim model.
    representative_atoms
        Representative atoms for capacity probing.
    frozen_indices
        Indices of frozen atoms.
    bo_enabled
        Whether Bayesian optimisation is enabled.
    """
    if not needs_workload_autotune(config, bo=bo_enabled):
        return config

    capacity = estimate_parallel_relaxation_capacity(
        ts_model,
        representative_atoms,
        config,
        frozen_indices=frozen_indices,
    )
    n_systems = capacity.n_systems

    updates: dict[str, Any] = {}
    bo_updates: dict[str, Any] = {}
    if config.num_placements is None:
        updates["num_placements"] = n_systems
    if (
        config.autobatcher_max_memory_scaler is None
        and capacity.max_memory_scaler is not None
    ):
        updates["autobatcher_max_memory_scaler"] = capacity.max_memory_scaler
    if bo_enabled:
        if config.bo.initial_random is None:
            bo_updates["initial_random"] = n_systems
        if config.bo.batch_size is None:
            bo_updates["batch_size"] = n_systems

    resolved_bo = replace(config.bo, **bo_updates) if bo_updates else config.bo
    resolved = replace(config, bo=resolved_bo, **updates)

    msg = (
        f"Autotuned workload: parallel={n_systems}, "
        f"num_placements={resolved.num_placements}"
    )
    if bo_enabled:
        eval_budget = resolved_bo_eval_budget(resolved)
        msg += (
            f", bo_initial={resolved.bo.initial_random}, "
            f"bo_batch={resolved.bo.batch_size}, "
            f"bo_batches={resolved.bo.total_batches} "
            f"(eval_budget={eval_budget}, "
            f"scaler={resolved.autobatcher_max_memory_scaler})"
        )
    else:
        msg += f", scaler={resolved.autobatcher_max_memory_scaler}"
    logger.info("%s", msg)
    return resolved


def resolve_workload_from_geometry(
    config: AdsorptionConfig,
    *,
    ts_model,
    conformers: list[Atoms],
    slab_atoms: Atoms,
    slab_for_sites: Atoms,
    smiles: str,
    material_type: str,
    site_context: SiteContext | None,
    freeze_ref: Atoms | None,
    bo_enabled: bool,
    symmetry_broken: bool = False,
    conformer_energies: list[float] | None = None,
) -> AdsorptionConfig:
    """Resolve workload from substrate geometry, resolving site context if unset."""
    if site_context is None:
        site_context = site_context_for_sampling(
            slab_for_sites,
            config,
            site_context,
            material_type=material_type,
            symmetry_broken=symmetry_broken,
            full_slab=slab_atoms,
        )
    resolved_freeze_ref = freeze_ref if freeze_ref is not None else slab_atoms
    frozen_indices = frozen_indices_from_constraints(resolved_freeze_ref)
    representative_atoms = build_representative_relaxation_atoms(
        conformers,
        slab_atoms,
        slab_for_sites,
        config,
        smiles,
        material_type=material_type,
        site_context=site_context,
        conformer_energies=conformer_energies,
    )
    return resolve_workload_config(
        config,
        ts_model=ts_model,
        representative_atoms=representative_atoms,
        frozen_indices=frozen_indices,
        bo_enabled=bo_enabled,
    )


def _build_surface_reference_slab(
    slab_atoms: Atoms,
    base_slab_for_frozen: Atoms | None,
    *,
    material_type: str,
) -> Atoms:
    """Build substrate-only reference slab with geometric PBC for *material_type*."""
    if base_slab_for_frozen is None:
        out = slab_atoms.copy()
        out.set_pbc(material_aware_pbc(material_type))
        return out

    n_sub = len(base_slab_for_frozen)
    if len(slab_atoms) < n_sub:
        raise ValueError(
            f"Covered slab ({len(slab_atoms)} atoms) is shorter than "
            f"base_slab_for_frozen ({n_sub}); cannot strip a substrate prefix"
        )
    surface_slab = slab_atoms[:n_sub].copy()
    surface_slab.set_cell(slab_atoms.get_cell())
    surface_slab.set_pbc(material_aware_pbc(material_type))
    return surface_slab


@dataclass
class ScreeningRunBootstrap:
    """Shared setup state for binding and saturation campaigns."""

    calculator: Any
    ts_model: Any
    ref: ReferenceEnergies
    t_ref_s: float
    slab: Substrate


def _bootstrap_screening_run(
    slab: Substrate,
    molecule_pairs: list[tuple[str, str]],
    config: AdsorptionConfig,
) -> ScreeningRunBootstrap:
    """Validate substrate, load MLIP, and compute reference energies."""
    # Inline import: workflow.reference imports ``_compute_slab_energy``
    # from this module (circular).
    from .reference import calculate_reference_energies

    slab_container = accept_substrate_for_api(slab, config=config)
    existing_calc = slab_container.atoms.calc
    if isinstance(existing_calc, TorchSimCalculator) and existing_calc.matches_setup(
        config.model_name, config.device, config.task_name, config.dispersion
    ):
        calculator = existing_calc
        ts_model = existing_calc._model
    else:
        calculator, ts_model = setup_single_model(
            config.model_name,
            config.device,
            task_name=config.task_name,
            dispersion=config.dispersion,
        )
    molecule_names = [name for _, name in molecule_pairs]
    smiles_list = [smiles for smiles, _ in molecule_pairs]
    t_ref_start = time.perf_counter()
    ref = calculate_reference_energies(
        slab_container,
        calculator,
        molecules=molecule_names,
        smiles_list=smiles_list,
        ts_model=ts_model,
        config=config,
    )
    t_ref_s = time.perf_counter() - t_ref_start
    return ScreeningRunBootstrap(
        calculator=calculator,
        ts_model=ts_model,
        ref=ref,
        t_ref_s=t_ref_s,
        slab=slab_container,
    )


@dataclass
class MoleculeScreeningContext:
    """Prepared substrate and workload state for one molecule screening pass."""

    slab: Substrate
    slab_for_sites: Atoms
    effective_base_slab_for_frozen: Atoms | None
    conformers: list[Atoms]
    site_context: SiteContext | None
    config: AdsorptionConfig
    E_slab: float
    E_mol: float
    t_conformers: float
    # MMFF/MLIP conformer energies aligned with ``conformers``; ``None`` when the
    # caller supplied conformers without them (placement then stays uniform).
    conformer_energies: list[float] | None = None

    @property
    def freeze_ref(self) -> Atoms:
        """Freeze / substrate-drift reference (falls back to full slab)."""
        return (
            self.effective_base_slab_for_frozen
            if self.effective_base_slab_for_frozen is not None
            else self.slab.atoms
        )


@dataclass(frozen=True)
class ScreeningPrepareRequest:
    """Keyword bundle for :func:`_prepare_molecule_screening`."""

    smiles: str
    molecule_name: str
    slab: Substrate
    calculator: Any
    reference_energies: ReferenceEnergies
    ts_model: Any
    config: AdsorptionConfig
    base_slab_for_frozen: Atoms | None = None
    base_slab_for_sites: Atoms | None = None
    slab_energy_override: float | None = None
    symmetry_broken: bool = False
    bo_enabled: bool = False
    conformers: list[Atoms] | None = None
    conformer_energies: list[float] | None = None
    skip_workload_autotune: bool = False
    site_context: SiteContext | None = None
    surface_type: str = "manual"
    debug_sites_step: int | None = None
    reference_smiles: str | None = None


def _missing_molecule_reference(
    molecule_name: str,
    config: AdsorptionConfig,
) -> ReferenceFailure:
    """Return a soft reference failure, or raise when configured to fail hard."""
    reason = f"missing reference energy for {molecule_name}"
    if config.fail_on_missing_reference:
        raise ValueError(
            f"{reason}; cannot continue with fail_on_missing_reference=True"
        )
    logger.warning("%s", reason)
    return ReferenceFailure(reason=reason)


def _conformer_failure_or_raise(
    molecule_name: str,
    config: AdsorptionConfig,
) -> ConformerFailure:
    """Return a soft conformer failure, or raise when ``fail_on_conformer_failure`` is set."""
    reason = could_not_generate_conformers(molecule_name)
    if config.fail_on_conformer_failure:
        raise OptimizationError(reason)
    logger.warning("%s", reason)
    return ConformerFailure(reason=reason)


def _resolve_or_create_conformers(
    reference_energies: ReferenceEnergies,
    molecule_name: str,
    smiles: str,
    *,
    calculator: Any,
    config: AdsorptionConfig,
    ts_model: Any,
    create_fn: Callable[..., tuple[list[Atoms], list[float]] | None] | None = None,
) -> tuple[list[Atoms], list[float]] | None:
    """Return cached or freshly generated conformer pack, or ``None`` if empty."""
    pack = reference_energies.get_conformer_pack(molecule_name)
    if pack is None:
        creator = create_conformers_from_smiles if create_fn is None else create_fn
        pack = creator(
            smiles,
            calculator=calculator,
            config=config,
            ts_model=ts_model,
        )
    return pack if pack is not None and pack[0] else None


def _prepare_molecule_screening(
    request: ScreeningPrepareRequest,
) -> tuple[MoleculeScreeningContext | None, FailureSummary | None, str]:
    """Run shared screening preamble; return ``(context, failure, reference_smiles)``."""
    resolved_reference = (
        request.smiles if request.reference_smiles is None else request.reference_smiles
    )
    E_slab = (
        request.slab_energy_override
        if request.slab_energy_override is not None
        else request.reference_energies.slab_energy
    )
    E_mol = request.reference_energies.get_molecule_energy(request.molecule_name)
    if E_mol is None:
        return (
            None,
            _missing_molecule_reference(request.molecule_name, request.config),
            resolved_reference,
        )

    conformers = request.conformers
    conformer_energies = request.conformer_energies
    t0 = time.perf_counter()
    if conformers is None:
        pack = _resolve_or_create_conformers(
            request.reference_energies,
            request.molecule_name,
            request.smiles,
            calculator=request.calculator,
            config=request.config,
            ts_model=request.ts_model,
        )
        if pack is not None:
            conformers, conformer_energies = pack
    t_conformers = time.perf_counter() - t0
    if not conformers:
        return (
            None,
            _conformer_failure_or_raise(request.molecule_name, request.config),
            resolved_reference,
        )
    if conformer_energies is not None and len(conformer_energies) != len(conformers):
        raise ValueError(
            f"conformer_energies length {len(conformer_energies)} does not match "
            f"{len(conformers)} conformers for {request.molecule_name}"
        )

    substrate_ref = prepare_substrate_for_screening(
        request.slab,
        conformers,
        request.base_slab_for_frozen,
        request.config,
        base_slab_for_sites=request.base_slab_for_sites,
    )
    slab_for_sites = substrate_ref.slab_for_sites
    effective_base_slab_for_frozen = substrate_ref.effective_base_slab_for_frozen

    site_context = request.site_context
    resolved_sites_here = site_context is None
    site_context = site_context_for_sampling(
        slab_for_sites,
        request.config,
        site_context,
        material_type=request.slab.material_type,
        symmetry_broken=request.symmetry_broken,
        full_slab=request.slab.atoms,
    )
    # Binding resolves here; saturation multi-mol dumps once per step at the
    # shared resolve site so we do not rewrite the same overlays per molecule.
    if resolved_sites_here:
        _dump_debug_sites_if_enabled(
            slab_for_sites,
            site_context,
            request.config,
            request.surface_type,
            step=request.debug_sites_step,
        )

    if request.skip_workload_autotune or not needs_workload_autotune(
        request.config, bo=request.bo_enabled
    ):
        resolved = request.config
    else:
        resolved = resolve_workload_from_geometry(
            request.config,
            ts_model=request.ts_model,
            conformers=conformers,
            slab_atoms=request.slab.atoms,
            slab_for_sites=slab_for_sites,
            smiles=request.smiles,
            material_type=request.slab.material_type,
            site_context=site_context,
            freeze_ref=effective_base_slab_for_frozen,
            bo_enabled=request.bo_enabled,
            conformer_energies=conformer_energies,
        )
    if not request.bo_enabled:
        require_num_placements(resolved)

    return (
        MoleculeScreeningContext(
            slab=request.slab,
            slab_for_sites=slab_for_sites,
            effective_base_slab_for_frozen=effective_base_slab_for_frozen,
            conformers=conformers,
            site_context=site_context,
            config=resolved,
            E_slab=E_slab,
            E_mol=E_mol,
            t_conformers=t_conformers,
            conformer_energies=conformer_energies,
        ),
        None,
        resolved_reference,
    )


def require_num_placements(config: AdsorptionConfig, suffix: str = "") -> int:
    """Return ``config.num_placements`` or raise when unset."""
    if config.num_placements is None:
        raise ValueError(f"num_placements must be set {suffix}".rstrip())
    return config.num_placements


def empty_worklist_early_exit(
    molecule_pairs: Sequence[tuple[str, str]],
    load_status: str,
    *,
    surface_type: str,
    listed_csv_name: str,
) -> bool:
    """Warn and return ``True`` when the worklist is empty (binding and saturation)."""
    if molecule_pairs:
        return False
    listed_csv = (results_dir_for(surface_type) / listed_csv_name).as_posix()
    if load_status == "all_skipped":
        logger.warning(
            "No molecules to process: all inputs already listed in %s. "
            "Set skip_existing=False (or skip_saturation_file=False) to rerun.",
            listed_csv,
        )
    elif load_status == "empty_file":
        logger.warning(
            "No molecules to process: input file empty or no valid rows. "
            "Expected CSV columns smiles and name."
        )
    return True


def _normalize_molecules_input(
    molecules: Sequence[tuple[str, str]] | tuple[str, str] | str,
    *,
    skip_existing: bool,
    surface_type: str,
    skip_saturation_file: bool = False,
    multi_molecule_saturation: bool = False,
    warn_skipped: bool = True,
    all_names_out: list[str] | None = None,
    config: AdsorptionConfig | None = None,
    material_type: str | None = None,
) -> tuple[list[tuple[str, str]], str, str]:
    """Normalize campaign *molecules* input to ``(pairs, load_status, source)``."""
    if isinstance(molecules, str):
        all_smiles, all_molecules = _read_molecules_csv(molecules)
        source = molecules
    elif isinstance(molecules, (list, tuple)) and not molecules:
        all_smiles, all_molecules = [], []
        source = "<inline-molecules>"
    else:
        raw_pairs = _normalize_molecule_pairs(molecules)
        all_smiles = [smiles for smiles, _ in raw_pairs]
        all_molecules = [name for _, name in raw_pairs]
        source = "<inline-molecules>"

    if all_names_out is not None:
        all_names_out.extend(all_molecules)

    molecule_names, smiles_list, load_status = _select_molecules_for_processing(
        all_molecules=all_molecules,
        all_smiles=all_smiles,
        skip_existing=skip_existing,
        skip_saturation_file=skip_saturation_file,
        results_dir=results_dir_or_manual(surface_type),
        multi_molecule_saturation=multi_molecule_saturation,
        warn_skipped=warn_skipped,
        config=config,
        material_type=material_type,
    )
    pairs = list(zip(smiles_list, molecule_names, strict=True))
    return pairs, load_status, source


def _read_molecules_csv(csv_file: str) -> tuple[list[str], list[str]]:
    """Read a two-column (smiles, name) CSV, skipping a recognized header row."""
    smiles_aliases = {"smiles", "smile", "smi"}
    name_aliases = {"name", "molecule", "mol", "molecules"}

    with open(csv_file, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))

    if not rows:
        return [], []

    start = 0
    if len(rows[0]) >= 2:
        col0 = rows[0][0].strip().lower()
        col1 = rows[0][1].strip().lower()
        if col0 in smiles_aliases and col1 in name_aliases:
            start = 1

    raw_pairs: list[tuple[str, str]] = []
    for row in rows[start:]:
        if len(row) < 2:
            continue
        smiles = row[0].strip()
        name = row[1].strip()
        if not smiles or not name or smiles.lower() == "nan" or name.lower() == "nan":
            continue
        raw_pairs.append((smiles, name))
    if not raw_pairs:
        return [], []
    normalized = _normalize_molecule_pairs(raw_pairs)
    return [smi for smi, _ in normalized], [name for _, name in normalized]


def load_molecules(
    csv_file: str = "smiles.csv",
    skip_existing: bool = True,
    surface_type: str | None = None,
    skip_saturation_file: bool = False,
    *,
    multi_molecule_saturation: bool = False,
    warn_skipped: bool = True,
    config: AdsorptionConfig | None = None,
    material_type: str | None = None,
) -> tuple[list[str], list[str], str]:
    """Load molecules from a two-column (smiles, name) CSV.

    Parameters
    ----------
    csv_file
        Path to the CSV file.
    skip_existing
        Whether to skip molecules already listed in
        ``ADSORPTION_ENERGIES_DETAILED_CSV``. Ignored when
        ``skip_saturation_file=True`` (saturation skips consult
        ``SATURATION_SUMMARY_CSV`` only).
    surface_type
        Surface type label.
    skip_saturation_file
        Whether to skip based on ``SATURATION_SUMMARY_CSV`` (takes precedence
        over ``skip_existing``).
    multi_molecule_saturation
        When True with multiple molecules, match the combined saturation label.
    warn_skipped
        Log a warning when existing entries are skipped.
    config
        Optional configuration used to verify existing ``context_hash`` rows
        match when ``skip_existing=True``.
    material_type
        Optional substrate material type paired with *config*.
    """
    results_dir = results_dir_or_manual(surface_type)
    all_smiles, all_molecules = _read_molecules_csv(csv_file)

    return _select_molecules_for_processing(
        all_molecules=all_molecules,
        all_smiles=all_smiles,
        skip_existing=skip_existing,
        skip_saturation_file=skip_saturation_file,
        results_dir=results_dir,
        multi_molecule_saturation=multi_molecule_saturation,
        warn_skipped=warn_skipped,
        config=config,
        material_type=material_type,
    )


def _normalize_molecule_pairs(
    molecule_pairs: Sequence[tuple[str, str]] | tuple[str, str],
) -> list[tuple[str, str]]:
    raw_pairs: Sequence[Any]
    if (
        isinstance(molecule_pairs, tuple)
        and len(molecule_pairs) == 2
        and not isinstance(molecule_pairs[0], tuple)
        and not isinstance(molecule_pairs[1], tuple)
    ):
        raw_pairs = [molecule_pairs]
    elif isinstance(molecule_pairs, Sequence) and not isinstance(
        molecule_pairs, (str, bytes)
    ):
        raw_pairs = molecule_pairs
    else:
        raise TypeError(
            "molecules must be a (smiles, name) pair or sequence of (smiles, name) pairs"
        )

    normalized: list[tuple[str, str]] = []
    for pair in raw_pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(
                "molecules must contain only (smiles, molecule_name) tuples"
            )
        smiles, molecule_name = pair
        if not isinstance(smiles, str) or not isinstance(molecule_name, str):
            raise TypeError(
                "molecules must contain only (smiles: str, molecule_name: str) tuples"
            )
        cleaned_smiles = smiles.strip()
        if not cleaned_smiles:
            raise ValueError("molecule SMILES must be a non-empty string")
        safe_name = validate_safe_path_label(molecule_name, field_name="molecule_name")
        normalized.append((cleaned_smiles, safe_name))
    require_unique_molecule_names([name for _, name in normalized])
    return normalized


def _select_molecules_for_processing(
    *,
    all_molecules: list[str],
    all_smiles: list[str],
    skip_existing: bool,
    skip_saturation_file: bool,
    results_dir: Path | str,
    multi_molecule_saturation: bool = False,
    warn_skipped: bool = True,
    config: AdsorptionConfig | None = None,
    material_type: str | None = None,
) -> tuple[list[str], list[str], str]:
    if not all_molecules:
        return [], [], "empty_file"
    if not (skip_existing or skip_saturation_file):
        return all_molecules, all_smiles, "ok"

    results_path = Path(results_dir)
    if skip_saturation_file:
        summary = results_path / SATURATION_SUMMARY_CSV
        summary_columns: tuple[str, ...] = SATURATION_KEY_COLUMNS
    else:
        summary = results_path / ADSORPTION_ENERGIES_DETAILED_CSV
        summary_columns = ("molecule",)
    existing_df = _read_csv_or_none(summary)
    if existing_df is None:
        if not summary.exists():
            logger.debug("No existing summary at %s", summary)
        existing_molecules: set[str] = set()
    else:
        if config is not None and "context_hash" in existing_df.columns:
            existing_hashes = {
                str(v).strip()
                for v in existing_df["context_hash"].dropna().tolist()
                if str(v).strip()
            }
            if existing_hashes:
                active_cuda = _device_key("cuda")
                device_aliases = {config.device}
                if config.device == "cuda":
                    device_aliases.add(active_cuda)
                elif config.device == active_cuda:
                    device_aliases.add("cuda")
                candidate_materials = (
                    (material_type,)
                    if material_type is not None
                    else tuple(MATERIAL_PBC)
                )
                allowed_hashes = {
                    ComputationContext.from_config(
                        replace(config, device=dev), material_type=mt
                    ).settings_hash()
                    for dev in device_aliases
                    for mt in candidate_materials
                }
                mismatched = sorted(existing_hashes - allowed_hashes)
                if mismatched:
                    raise ValueError(
                        f"Existing results in {summary} were computed with different "
                        f"settings (context_hash={mismatched}, expected "
                        f"{sorted(allowed_hashes)}). Pass a distinct surface_type "
                        "or set skip_existing=False to avoid mixing incompatible "
                        "results."
                    )
        existing_molecules = {
            str(v)
            for col in summary_columns
            if col in existing_df.columns
            for v in existing_df[col].values
            if pd.notna(v)
        }

    if skip_existing and skip_saturation_file:
        skip_flag = "skip_existing=False, skip_saturation_file=False"
    elif skip_saturation_file:
        skip_flag = "skip_saturation_file=False"
    else:
        skip_flag = "skip_existing=False"
    if skip_saturation_file and multi_molecule_saturation and len(all_molecules) > 1:
        combo_label = saturation_molecule_label(all_molecules)
        if combo_label in existing_molecules:
            if warn_skipped:
                logger.warning(
                    "Skipped already-processed multi-molecule saturation %r "
                    "listed in %s. Set %s to force a fresh run",
                    combo_label,
                    summary,
                    skip_flag,
                )
            return [], [], "all_skipped"
        return all_molecules, all_smiles, "ok"

    kept = [
        (m, s)
        for m, s in zip(all_molecules, all_smiles, strict=True)
        if m not in existing_molecules
    ]
    skipped = len(all_molecules) - len(kept)
    if skipped > 0 and warn_skipped:
        logger.warning(
            "Skipped %d already-processed molecule(s) listed in %s. "
            "Set %s to force a fresh run",
            skipped,
            summary,
            skip_flag,
        )
    if not kept:
        return [], [], "all_skipped"
    molecules, smiles = map(list, zip(*kept, strict=True))
    return molecules, smiles, "ok"


def _maybe_write_initial_placements(
    combined_list: Sequence[Atoms],
    placement_ids: Sequence[int],
    *,
    config: AdsorptionConfig,
    surface_type: str,
    molecule_name: str,
    step: int | None = None,
    batch_prefix: str | None = None,
) -> None:
    """Write ``initial_<pid>.xyz`` debug files when ``debug_write_initial_placements`` is set."""
    if not config.debug_write_initial_placements or not combined_list:
        return
    xyz_dir = molecule_all_xyz_dir(results_dir_for(surface_type), molecule_name)
    prefix_parts: list[str] = []
    if step is not None:
        prefix_parts.append(f"step{int(step):02d}")
    if batch_prefix:
        prefix_parts.append(str(batch_prefix))
    name_prefix = f"{'_'.join(prefix_parts)}_" if prefix_parts else ""
    for combined, pid in zip(combined_list, placement_ids, strict=True):
        path = xyz_dir / f"{name_prefix}initial_{pid:03d}.xyz"
        _write_clean_xyz(combined, str(path))
    logger.info(
        "Wrote %d initial placement XYZ files to %s",
        len(combined_list),
        xyz_dir,
    )
