"""Sequential and multi-molecule saturation workflow entry points."""

import copy
import logging
import math
import numbers
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

import numpy as np
from ase import Atoms

from .._logging import log_context, log_prefix_context
from .._numeric_defaults import SITE_BASE_PREFIX_ATOL_ANG
from ..config import AdsorptionConfig
from ..conformers import create_conformers_from_smiles
from ..exceptions import OptimizationError
from ..filters import (
    _fingerprint_from_mol,
    _mol_from_smiles,
    _ReferenceFingerprint,
    check_decomposition,
    require_rdkit_chem,
)
from ..models import (
    BOStepMemory,
    BOTransferInfo,
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    ReferenceEnergies,
    SaturationRunResult,
    SaturationStepResult,
    ScreeningResult,
    merge_bo_step_memories,
    windowed_bo_step_memories,
)
from ..optimization import TorchSimCalculator
from ..placement._material import symmetry_mode_for_material
from ..placement.generators import (
    distribute_placement_budget,
    estimate_conformer_count,
)
from ..placement.site_context import SiteContext, site_context_for_sampling
from ..reporting import FailureSummary
from ..result_paths import SATURATION_SUMMARY_CSV, results_dir_or_manual
from ..surface_prep import Substrate, apply_material_pbc
from ..surface_prep.freeze import frozen_indices_from_constraints
from ..symmetry import SymmetryAnalysisError, SymmetryAnalyzer
from . import bayesian as _bayesian_mod
from . import core as _core_mod
from .bayesian import process_molecule_bayesian
from .core import process_molecule
from .joint_tuplet import (
    JointTupletScreenOutcome,
    commit_best_joint_config,
    joint_winning_molecule_label,
    process_joint_tuplet_bayesian,
    screen_joint_tuplet_homogeneous,
    screen_joint_tuplet_multi,
)
from .shared import (
    MoleculeScreenOutcome,
    _adsorbate_unit_count_ok,
    _bootstrap_screening_run,
    _build_surface_reference_slab,
    _compute_slab_energy,
    _conformer_failure_or_raise,
    _dump_debug_sites_if_enabled,
    _missing_molecule_reference,
    _normalize_molecules_input,
    _select_molecules_for_processing,
    adsorption_ranking_energy,
    empty_worklist_early_exit,
    joint_config_ranking_energy,
    needs_workload_autotune,
    require_num_placements,
    require_saturation_activity,
    resolve_saturation_activities,
    resolve_saturation_step_workload_config,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SaturationSlabRefs:
    """Growing start, site/occupancy cut, and freeze references for saturation."""

    initial_slab: Atoms
    site_base: Atoms
    freeze_ref: Atoms


def _require_prefix_len(n: int, n_initial: int, label: str) -> None:
    if n <= 0 or n > n_initial:
        raise ValueError(f"{label}={n} must be in [1, {n_initial}] (len(substrate))")


def _require_site_base_prefix_match(
    initial_slab: Atoms,
    site_atoms: Atoms,
    *,
    label: str = "base_slab_for_sites",
    atol: float = SITE_BASE_PREFIX_ATOL_ANG,
) -> None:
    """Raise if *site_atoms* is not a chemical+positional prefix of *initial_slab*."""
    n = len(site_atoms)
    prefix_nums = np.asarray(initial_slab.get_atomic_numbers()[:n], dtype=int)
    got_nums = np.asarray(site_atoms.get_atomic_numbers(), dtype=int)
    if prefix_nums.shape != got_nums.shape or not np.array_equal(prefix_nums, got_nums):
        raise ValueError(f"{label} atomic numbers must match substrate.atoms[:{n}]")
    prefix = np.array(initial_slab.get_positions()[:n], dtype=float, copy=True)
    got = np.array(site_atoms.get_positions(), dtype=float, copy=True)
    if prefix.shape != got.shape or not np.allclose(prefix, got, atol=atol, rtol=0.0):
        raise ValueError(
            f"{label} positions must match substrate.atoms[:{n}] within {atol} Å"
        )


def resolve_saturation_slab_refs(
    initial_slab: Atoms,
    process_kwargs: dict[str, Any] | None,
) -> SaturationSlabRefs:
    """Resolve site-base cut and freeze ref from saturation ``process_kwargs``.

    Recognized keys (index-explicit only):

    - ``base_slab_for_sites_n``: int prefix length ``N``
    - ``base_slab_for_sites``: ``Atoms`` whose length is the site cut
    - ``base_slab_for_frozen``: freeze override; dual-use site cut when no
      site-cut keys are set

    Default (no overrides): site base and freeze ref are copies of *initial_slab*.
    """
    kwargs = dict(process_kwargs or {})
    site_atoms = kwargs.pop("base_slab_for_sites", None)
    site_n = kwargs.pop("base_slab_for_sites_n", None)
    freeze_override = kwargs.pop("base_slab_for_frozen", None)
    if kwargs:
        logger.warning(
            "Ignoring unrecognized saturation process_kwargs keys: %s",
            sorted(kwargs),
        )

    n_initial = len(initial_slab)
    has_site_cut = site_atoms is not None or site_n is not None

    if site_n is not None:
        if isinstance(site_n, bool) or not isinstance(site_n, numbers.Integral):
            raise ValueError(
                f"base_slab_for_sites_n must be an int, got {type(site_n)!r}"
            )
        site_n = int(site_n)
        _require_prefix_len(site_n, n_initial, "base_slab_for_sites_n")

    if freeze_override is not None:
        if not isinstance(freeze_override, Atoms):
            raise ValueError(
                f"base_slab_for_frozen must be ASE Atoms, got {type(freeze_override)!r}"
            )
        n_freeze = len(freeze_override)
        _require_prefix_len(n_freeze, n_initial, "len(base_slab_for_frozen)")
        _require_site_base_prefix_match(
            initial_slab, freeze_override, label="base_slab_for_frozen"
        )

    if site_atoms is not None:
        if not isinstance(site_atoms, Atoms):
            raise ValueError(
                f"base_slab_for_sites must be ASE Atoms, got {type(site_atoms)!r}"
            )
        n_site = len(site_atoms)
        _require_prefix_len(n_site, n_initial, "len(base_slab_for_sites)")
        _require_site_base_prefix_match(
            initial_slab, site_atoms, label="base_slab_for_sites"
        )
        if site_n is not None and site_n != n_site:
            raise ValueError(
                f"base_slab_for_sites length ({n_site}) must equal "
                f"base_slab_for_sites_n ({site_n})"
            )
        site_base = site_atoms.copy()
    elif site_n is not None:
        site_base = initial_slab[:site_n].copy()
    elif freeze_override is not None:
        site_base = freeze_override.copy()
    else:
        site_base = initial_slab.copy()

    freeze_ref = (
        freeze_override.copy() if freeze_override is not None else initial_slab.copy()
    )

    frozen = frozen_indices_from_constraints(freeze_ref)
    if frozen:
        if min(frozen) < 0:
            raise ValueError(
                f"FixAtoms on base_slab_for_frozen includes negative index {min(frozen)}"
            )
        if max(frozen) >= len(freeze_ref):
            raise ValueError(
                "FixAtoms on base_slab_for_frozen includes index "
                f"{max(frozen)} >= len(base_slab_for_frozen)={len(freeze_ref)}"
            )
    if (
        frozen
        and len(site_base) < n_initial
        and len(freeze_ref) == n_initial
        and max(frozen) < n_initial - 1
    ):
        logger.warning(
            "FixAtoms on freeze reference stop at index %d; atoms in the "
            "permanent covered slab beyond that index (through %d) will relax",
            max(frozen),
            n_initial - 1,
        )

    if has_site_cut:
        logger.info(
            "Saturation site base length=%d (permanent substrate length=%d)",
            len(site_base),
            n_initial,
        )

    return SaturationSlabRefs(
        initial_slab=initial_slab.copy(),
        site_base=site_base,
        freeze_ref=freeze_ref,
    )


def _record_saturation_failure(
    failure_summary_out: dict[str, FailureSummary] | None,
    key: str,
    failure: FailureSummary | None,
    *,
    clear_on_none: bool = False,
) -> None:
    if failure_summary_out is None:
        return
    if failure:
        failure_summary_out[key] = copy.deepcopy(failure)
    elif clear_on_none:
        failure_summary_out.pop(key, None)


def _require_bo_transfer_info(
    transfer_info: BOTransferInfo | None,
    molecule_name: str,
) -> BOTransferInfo:
    if transfer_info is None:
        raise ValueError(
            f"Bayesian screening for {molecule_name!r} returned no transfer_info"
        )
    return transfer_info


def _omega(
    result: ScreeningResult,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
) -> float:
    activity = require_saturation_activity(result.molecule, activity_by_molecule)
    return adsorption_ranking_energy(
        result.energy_adsorption,
        activity,
        temperature,
        pressure,
    )


def _omega_sort_key(
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
) -> Callable[[ScreeningResult], tuple[float, int, str]]:
    def key(result: ScreeningResult) -> tuple[float, int, str]:
        return (
            _omega(result, activity_by_molecule, temperature, pressure),
            result.placement_id,
            result.molecule,
        )

    return key


def _step_ranking_snapshot(
    *,
    committed: Sequence[ScreeningResult],
    pool_best: ScreeningResult,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    ranked_group: Sequence[ScreeningResult] | None = None,
) -> tuple[float, float, str]:
    """Return ``(Ω, E_ads, label)`` matching the stop-condition ranking.

    Prefer *committed*; on an empty commit use *ranked_group* (refused pack)
    so unbound joint steps still report ``Ω_tuplet``.
    """
    group = committed or ranked_group
    if group:
        omega = joint_config_ranking_energy(
            group,
            activity_by_molecule=activity_by_molecule,
            temperature=temperature,
            pressure=pressure,
        )
        return (
            omega,
            float(group[0].energy_adsorption),
            "Ω_tuplet" if len(group) > 1 else "Ω",
        )
    return (
        _omega(pool_best, activity_by_molecule, temperature, pressure),
        float(pool_best.energy_adsorption),
        "Ω",
    )


def _slab_after_saturation_step(atoms: Atoms, material_type: str) -> Substrate:
    """Build the next-step slab from a relaxed placement, restoring prep-time PBC."""
    slab_atoms = atoms.copy()
    if isinstance(atoms.calc, TorchSimCalculator):
        slab_atoms.calc = atoms.calc
    apply_material_pbc(slab_atoms, material_type)
    return Substrate(slab_atoms, material_type=material_type)


def _saturation_symmetry_broken_vs_reference(
    current_atoms: Atoms,
    reference_atoms: Atoms,
    *,
    symmetry_tolerance: float,
    material_type: str,
    reference_analyzer: SymmetryAnalyzer | None = None,
) -> bool:
    """Check whether symmetry vs *reference_atoms* is broken or analysis fails (treat as C1)."""
    analyzer = SymmetryAnalyzer(
        current_atoms,
        symmetry_tolerance=symmetry_tolerance,
        mode=symmetry_mode_for_material(material_type),
    )
    try:
        broken = analyzer.detect_symmetry_breaking(
            reference_atoms, reference_analyzer=reference_analyzer
        )
    except SymmetryAnalysisError as exc:
        logger.warning(
            "Symmetry analysis unavailable (%s); assuming C1",
            exc,
        )
        return True
    if broken:
        logger.debug("Symmetry broken; using full site sampling")
    return broken


@dataclass
class _BoMemoryState:
    """Per-adsorbate BO memory carried across saturation steps."""

    prior_step_memories: list[BOStepMemory | None] = field(default_factory=list)
    prior_cumulative_memory: BOStepMemory | None = None


def _bo_transfer_memory_in(
    config: AdsorptionConfig,
    state: _BoMemoryState,
) -> BOStepMemory | None:
    if not config.bo.transfer.enabled:
        return None
    if config.bo.transfer.mode == "cumulative_refit":
        return state.prior_cumulative_memory
    return windowed_bo_step_memories(
        state.prior_step_memories,
        window=config.bo.transfer.prior_step_window,
    )


def _commit_bo_memory_state(
    state: _BoMemoryState,
    new_memory: BOStepMemory | None,
    *,
    config: AdsorptionConfig,
) -> None:
    """Advance per-adsorbate BO memory after a screening call."""
    if not config.bo.transfer.enabled:
        return
    if config.bo.transfer.mode == "cumulative_refit":
        state.prior_cumulative_memory = merge_bo_step_memories(
            [state.prior_cumulative_memory, new_memory]
        )
        return
    state.prior_step_memories.append(new_memory)
    window = config.bo.transfer.prior_step_window
    if window is not None:
        del state.prior_step_memories[
            : max(0, len(state.prior_step_memories) - max(window, 0))
        ]


def _validate_distinct_bo_memories(
    bo_memories: dict[str, BOStepMemory | None],
    *,
    stage: str,
) -> None:
    """Fail fast if competing saturation tries to share BO state across adsorbates."""
    seen_by_id: dict[int, str] = {}
    for molecule, memory in bo_memories.items():
        if memory is None:
            continue
        other_molecule = seen_by_id.get(id(memory))
        if other_molecule is not None:
            raise RuntimeError(
                "Competing saturation BO state must remain independent per adsorbate "
                f"during {stage}; molecules {other_molecule!r} and {molecule!r} "
                "received the same BOStepMemory object"
            )
        seen_by_id[id(memory)] = molecule


def _n_at_saturation_from_steps(
    steps: Sequence[SaturationStepResult | MultiMolSaturationStepResult],
) -> int:
    """Total adsorbates folded onto the slab: sum of per-step ``n_added``.

    Bound steps contribute one placement each in one-molecule-per-step mode
    (n-tuplet steps contribute several); an unbound final step contributes zero,
    so the total always equals the number of adsorbates on the returned final
    slab.
    """
    return sum(step.n_added for step in steps)


def _reference_smiles_units_multi_molecule(
    active_molecules: list[str],
    active_smiles: dict[str, str],
    molecule_counts: dict[str, int],
    placing_molecule: str = "",
    pending_additions: Mapping[str, int] | None = None,
) -> list[str]:
    """SMILES for every adsorbate unit present in the *screened* structure.

    ``molecule_counts`` is read before ``record_step`` commits the step's
    winners, so it holds the units already on the slab. By default the
    candidate being screened contains exactly one pending unit of
    *placing_molecule*. n-tuplet flows pass ``pending_additions`` (molecule ->
    count committed this step) instead; the topology guard counts CONNECTED
    COMPONENTS of the screened structure, so the reference length must equal
    units-on-slab plus all pending units. ``molecule_counts`` stays the single
    source of truth.

    Parameters
    ----------
    active_molecules
        Molecule names competing in this run.
    active_smiles
        Molecule name -> SMILES mapping.
    molecule_counts
        Units already folded onto the slab per molecule.
    placing_molecule
        Molecule whose candidates are being screened.
    pending_additions
        Explicit pending units for this step; ``None`` means one unit of
        *placing_molecule* (legacy behavior).
    """
    pending: Mapping[str, int] = (
        {placing_molecule: 1} if pending_additions is None else pending_additions
    )
    units: list[str] = []
    for mol in active_molecules:
        n = molecule_counts.get(mol, 0) + pending.get(mol, 0)
        units.extend([active_smiles[mol]] * n)
    return units


def _scale_budget_for_tuplet(
    config: AdsorptionConfig,
    *,
    scale_num_placements: bool = True,
    scale_bo_initial: bool = True,
    scale_bo_batch: bool = True,
) -> AdsorptionConfig:
    """Divide autotuned workload capacity across tuplet members (conservative).

    Only fields that were autotuned (``None`` before workload resolution) are
    floor-divided by ``saturation_molecules_per_step``; explicit user-pinned
    values are preserved unchanged.
    """
    n_per_step = config.saturation_molecules_per_step
    if n_per_step <= 1:
        return config
    num_placements = config.num_placements
    scaled_num = (
        max(1, num_placements // n_per_step)
        if scale_num_placements and num_placements is not None
        else num_placements
    )
    initial_random = config.bo.initial_random
    batch_size = config.bo.batch_size
    scaled_init = (
        max(1, initial_random // n_per_step)
        if scale_bo_initial and initial_random is not None
        else initial_random
    )
    scaled_batch = (
        max(1, batch_size // n_per_step)
        if scale_bo_batch and batch_size is not None
        else batch_size
    )
    scaled_bo = (
        replace(
            config.bo,
            initial_random=scaled_init,
            batch_size=scaled_batch,
        )
        if scaled_init != initial_random or scaled_batch != batch_size
        else config.bo
    )
    if scaled_num == num_placements and scaled_bo is config.bo:
        return config
    logger.info(
        "n-tuplet mode: dividing probed workload capacity by %d -> "
        "num_placements=%s, bo_initial=%s, bo_batch=%s",
        n_per_step,
        scaled_num,
        scaled_bo.initial_random,
        scaled_bo.batch_size,
    )
    return replace(config, num_placements=scaled_num, bo=scaled_bo)


def _resolve_step_workload_config(
    config: AdsorptionConfig,
    *,
    bo_enabled: bool,
    ts_model: object,
    conformers: list[Atoms] | None,
    slab_atoms: Atoms,
    slab_for_sites: Atoms,
    smiles: str,
    base_slab_for_frozen: Atoms,
    symmetry_broken: bool,
    material_type: str,
    site_context: SiteContext | None = None,
    conformer_energies: list[float] | None = None,
) -> AdsorptionConfig:
    """Autotune and scale the step workload, or return *config* unchanged."""
    if not needs_workload_autotune(config, bo=bo_enabled):
        return config
    if conformers is None:
        raise ValueError("conformers required to resolve saturation workload config")
    auto_num = config.num_placements is None
    auto_init = bo_enabled and config.bo.initial_random is None
    auto_batch = bo_enabled and config.bo.batch_size is None
    resolved = resolve_saturation_step_workload_config(
        config,
        ts_model=ts_model,
        conformers=conformers,
        slab_atoms=slab_atoms,
        slab_for_sites=slab_for_sites,
        smiles=smiles,
        base_slab_for_frozen=base_slab_for_frozen,
        symmetry_broken=symmetry_broken,
        bo_enabled=bo_enabled,
        material_type=material_type,
        site_context=site_context,
        conformer_energies=conformer_energies,
    )
    return _scale_budget_for_tuplet(
        resolved,
        scale_num_placements=auto_num,
        scale_bo_initial=auto_init,
        scale_bo_batch=auto_batch,
    )


@dataclass(frozen=True)
class _SaturationRunContext:
    """Run-scoped immutable references shared across saturation helpers."""

    initial_slab: Atoms
    site_base: Atoms
    freeze_ref: Atoms
    calculator: object
    ts_model: object
    ref: ReferenceEnergies
    surface_type: str
    failure_summary_out: dict[str, FailureSummary] | None
    process_fn: Callable[..., MoleculeScreenOutcome]
    bo_enabled: bool
    activity_by_molecule: Mapping[str, float]
    material_type: str

    @property
    def permanent_slab_len(self) -> int:
        return len(self.initial_slab)


def _commit_sequential_step(
    results: Sequence[ScreeningResult],
    *,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
) -> tuple[ScreeningResult, list[ScreeningResult], list[ScreeningResult]]:
    """Pick the Ω-best sequential row and commit it when it binds."""
    best = min(
        results,
        key=_omega_sort_key(activity_by_molecule, temperature, pressure),
    )
    committed = (
        [best] if _omega(best, activity_by_molecule, temperature, pressure) < 0 else []
    )
    return best, committed, [best]


def _log_step_ranking(
    *,
    step: int,
    committed: Sequence[ScreeningResult],
    pool_best: ScreeningResult,
    activity_by_molecule: Mapping[str, float],
    temperature: float,
    pressure: float,
    style: Literal["single", "multi"],
    winning_molecule: str | None = None,
    ranked_group: Sequence[ScreeningResult] | None = None,
) -> None:
    """Log the stop-condition Ω / Ω_tuplet snapshot for one saturation step."""
    omega, e_ads, label = _step_ranking_snapshot(
        committed=committed,
        pool_best=pool_best,
        activity_by_molecule=activity_by_molecule,
        temperature=temperature,
        pressure=pressure,
        ranked_group=ranked_group,
    )
    score = f"{label} = {omega:.4f} eV (E_ads = {e_ads:.4f} eV"
    if style == "single":
        if len(committed) > 1:
            detail = f"{score}, {len(committed)} units)"
        elif committed:
            detail = f"{score}, placement {committed[0].placement_id})"
        else:
            detail = f"no commit ({score}, placement {pool_best.placement_id})"
    elif style == "multi":
        if winning_molecule is None:
            raise ValueError("winning_molecule is required for multi ranking logs")
        if len(committed) > 1:
            winners = ",".join(p.molecule for p in committed)
            detail = f"winners = {winners}, {score}, {len(committed)} units)"
        elif committed:
            detail = f"winner = {winning_molecule}, {score})"
        else:
            detail = f"no commit (best = {winning_molecule}, {score})"
    else:
        raise ValueError(f"unknown ranking log style: {style!r}")
    logger.info("Step %d: %s", step, detail)


def _saturation_adsorbate_topology_ok(
    atoms: Atoms,
    *,
    base_slab_len: int,
    reference_unit_smiles: list[str],
    config: AdsorptionConfig,
    material_type: str,
) -> tuple[bool, str]:
    """Return whether the full adsorbate pool has the expected unit count.

    This guard is intentionally connectivity-only: it blocks adsorbate coupling
    (merged fragments) or unexpected splits while allowing strong
    adsorbate-material interactions that do not change adsorbate connectivity.
    """
    return _adsorbate_unit_count_ok(
        atoms,
        base_slab_len=base_slab_len,
        expected_units=len(reference_unit_smiles),
        config=config,
        material_type=material_type,
    )


def _joint_topology_check(
    *,
    base_slab: Atoms,
    reference_unit_smiles: list[str],
    smiles_by_molecule: Mapping[str, str],
    config: AdsorptionConfig,
    material_type: str,
) -> Callable[[Atoms, list[str], list[tuple[int, int]]], tuple[bool, str]] | None:
    """Return a per-unit decomposition + cross-adsorbate connectivity guard, or ``None``."""
    check_decomp = not config.skip_topology_check
    check_rearrange = bool(config.saturation_discard_topology_rearrangements)
    if not check_decomp and not check_rearrange:
        return None

    ref_fps: dict[str, _ReferenceFingerprint | None] = {}
    if check_decomp:
        require_rdkit_chem("check_decomposition")
        for name, smi in smiles_by_molecule.items():
            ref_mol = _mol_from_smiles(smi)
            ref_fps[name] = (
                _fingerprint_from_mol(ref_mol) if ref_mol is not None else None
            )

    def topology_check(
        opt_atoms: Atoms,
        pending_names: list[str],
        unit_ranges: list[tuple[int, int]],
    ) -> tuple[bool, str]:
        if check_decomp:
            for k, (name, (start, end)) in enumerate(
                zip(pending_names, unit_ranges, strict=True)
            ):
                unit_atoms = opt_atoms[start:end]
                ok, reason = check_decomposition(
                    unit_atoms,
                    reference_smiles=smiles_by_molecule.get(name),
                    surface_symbols=None,
                    connectivity_multiplier=float(config.connectivity_multiplier),
                    adsorbate_prefix_atoms=0,
                    material_type=material_type,
                    reference_fingerprint=ref_fps.get(name),
                )
                if not ok:
                    return False, f"unit {k} ({name}): {reason}"
        if check_rearrange:
            reference_units = [
                *reference_unit_smiles,
                *(smiles_by_molecule[name] for name in pending_names),
            ]
            return _saturation_adsorbate_topology_ok(
                opt_atoms,
                base_slab_len=len(base_slab),
                reference_unit_smiles=reference_units,
                config=config,
                material_type=material_type,
            )
        return True, "ok"

    return topology_check


def _filter_saturation_topology_results(
    results: list[ScreeningResult],
    *,
    base_slab_len: int,
    reference_unit_smiles: list[str],
    config: AdsorptionConfig,
    material_type: str,
) -> list[ScreeningResult]:
    """Drop candidates with adsorbate rearrangement before best-slab selection."""
    if not config.saturation_discard_topology_rearrangements:
        return results

    kept: list[ScreeningResult] = []
    discarded = 0
    for entry in results:
        ok, reason = _saturation_adsorbate_topology_ok(
            entry.atoms,
            base_slab_len=base_slab_len,
            reference_unit_smiles=reference_unit_smiles,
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


class _SaturationStepPreamble(NamedTuple):
    symmetry_broken: bool
    E_slab: float
    ref_step: ReferenceEnergies


def _saturation_step_preamble(
    *,
    step: int,
    current_slab: Substrate,
    reference_slab_for_symmetry: Atoms,
    symmetry_broken: bool,
    calculator: object,
    ref: ReferenceEnergies,
    config: AdsorptionConfig,
    log_label: str,
    reference_analyzer: SymmetryAnalyzer,
) -> _SaturationStepPreamble:
    """Shared per-step setup before molecule screening."""
    if step > 1 and not symmetry_broken:
        # Substrate only: adsorbates would always flip the space-group fingerprint.
        substrate_for_symmetry = _build_surface_reference_slab(
            current_slab.atoms,
            reference_slab_for_symmetry,
            material_type=current_slab.material_type,
        )
        symmetry_broken = _saturation_symmetry_broken_vs_reference(
            substrate_for_symmetry,
            reference_slab_for_symmetry,
            symmetry_tolerance=config.symmetry_tolerance,
            material_type=current_slab.material_type,
            reference_analyzer=reference_analyzer,
        )

    E_slab = (
        ref.slab_energy
        if step == 1
        else _compute_slab_energy(
            current_slab.atoms,
            calculator,
            label=f"{log_label} slab",
        )
    )
    if not math.isfinite(E_slab):
        raise OptimizationError(
            f"Non-finite {log_label} slab energy at step {step}: {E_slab}"
        )
    ref_step = ReferenceEnergies(
        slab_energy=E_slab,
        molecule_energies=ref.molecule_energies,
        conformer_packs=ref.conformer_packs,
    )
    return _SaturationStepPreamble(symmetry_broken, E_slab, ref_step)


def _screen_saturation_molecule(
    ctx: _SaturationRunContext,
    *,
    smiles: str,
    molecule_name: str,
    current_slab: Substrate,
    preamble: _SaturationStepPreamble,
    config: AdsorptionConfig,
    bo_state: _BoMemoryState | None,
    reference_unit_smiles: list[str],
    conformers: list[Atoms] | None = None,
    conformer_energies: list[float] | None = None,
    site_context: object | None = None,
    debug_sites_step: int | None = None,
) -> tuple[list[ScreeningResult], BOTransferInfo | None, BOStepMemory | None]:
    """Run one molecule's place/opt/filter for a saturation step."""
    kwargs: dict[str, Any] = {
        "ts_model": ctx.ts_model,
        "config": config,
        "surface_type": ctx.surface_type,
        "reference_smiles": smiles,
        "base_slab_for_frozen": ctx.freeze_ref,
        "base_slab_for_sites": ctx.site_base,
        "slab_energy_override": preamble.E_slab,
        "symmetry_broken": preamble.symmetry_broken,
        "conformers": conformers,
        "conformer_energies": conformer_energies,
        "skip_workload_autotune": True,
        "site_context": site_context,
        "debug_sites_step": debug_sites_step,
    }
    if ctx.bo_enabled:
        kwargs["bo_step_memory_in"] = (
            _bo_transfer_memory_in(config, bo_state) if bo_state is not None else None
        )

    already_topology_filtered = (
        ctx.process_fn
        in (_core_mod.process_molecule, _bayesian_mod.process_molecule_bayesian)
        and config.saturation_discard_topology_rearrangements
        and not config.skip_topology_check
    )
    if already_topology_filtered:
        kwargs["expected_adsorbate_units"] = len(reference_unit_smiles)
        kwargs["permanent_slab_len"] = ctx.permanent_slab_len

    outcome = ctx.process_fn(
        smiles,
        molecule_name,
        current_slab,
        ctx.calculator,
        preamble.ref_step,
        **kwargs,
    )
    if ctx.bo_enabled:
        transfer_info = _require_bo_transfer_info(outcome.transfer_info, molecule_name)
        new_memory = outcome.bo_memory
    else:
        transfer_info = None
        new_memory = None

    filtered = (
        list(outcome.results)
        if already_topology_filtered
        else _filter_saturation_topology_results(
            list(outcome.results),
            base_slab_len=ctx.permanent_slab_len,
            reference_unit_smiles=reference_unit_smiles,
            config=config,
            material_type=current_slab.material_type,
        )
    )
    _record_saturation_failure(
        ctx.failure_summary_out,
        molecule_name,
        outcome.failure_summary,
        clear_on_none=bool(filtered),
    )
    return filtered, transfer_info, new_memory


def _resolve_conformer_packs_for_molecules(
    ctx: _SaturationRunContext,
    smiles_list: Sequence[str],
    molecules: Sequence[str],
    *,
    config: AdsorptionConfig,
    check_reference: bool = True,
) -> dict[str, tuple[list[Atoms], list[float]]]:
    """Resolve conformer packs for each molecule, recording missing refs/conformers."""
    packs: dict[str, tuple[list[Atoms], list[float]]] = {}
    for smi, mol in zip(smiles_list, molecules, strict=True):
        if check_reference and ctx.ref.get_molecule_energy(mol) is None:
            _record_saturation_failure(
                ctx.failure_summary_out, mol, _missing_molecule_reference(mol, config)
            )
            continue
        pack = ctx.ref.get_conformer_pack(mol)
        if pack is None:
            pack = create_conformers_from_smiles(
                smi,
                calculator=ctx.calculator,
                config=config,
                ts_model=ctx.ts_model,
            )
        if pack is None or not pack[0]:
            _record_saturation_failure(
                ctx.failure_summary_out,
                mol,
                _conformer_failure_or_raise(mol, config),
            )
            continue
        packs[mol] = pack
    return packs


def _resolve_joint_tuplet_step(
    ctx: _SaturationRunContext,
    *,
    step: int,
    slab: Substrate,
    preamble: _SaturationStepPreamble,
    config: AdsorptionConfig,
    step_site_context: SiteContext,
    active_molecules: Sequence[str],
    active_smiles: Mapping[str, str],
    conformer_cache: Mapping[str, tuple[list[Atoms], list[float]]],
    reference_unit_smiles: list[str],
    bo_state: _BoMemoryState | None = None,
    multi: bool = False,
) -> (
    tuple[
        JointTupletScreenOutcome,
        ScreeningResult,
        list[ScreeningResult],
        list[ScreeningResult],
        BOTransferInfo | None,
    ]
    | None
):
    """Run one joint n-tuplet screening step, record failures, and commit best."""
    topology_check = _joint_topology_check(
        base_slab=ctx.initial_slab,
        reference_unit_smiles=reference_unit_smiles,
        smiles_by_molecule=active_smiles,
        config=config,
        material_type=slab.material_type,
    )
    transfer_info: BOTransferInfo | None = None
    if multi:
        joint_out = screen_joint_tuplet_multi(
            active_molecules=active_molecules,
            active_smiles=active_smiles,
            conformer_cache=conformer_cache,
            current_slab=slab,
            calculator=ctx.calculator,
            ref_step=preamble.ref_step,
            ts_model=ctx.ts_model,
            config=config,
            base_slab=ctx.freeze_ref,
            E_slab=preamble.E_slab,
            site_context=step_site_context,
            symmetry_broken=preamble.symmetry_broken,
            topology_check=topology_check,
            log_prefix=f"Multi-mol saturation | step {step} | ",
            site_base=ctx.site_base,
            surface_type=ctx.surface_type,
        )
    else:
        molecule = active_molecules[0]
        smiles = active_smiles[molecule]
        conformers, conformer_energies = conformer_cache[molecule]
        if ctx.bo_enabled:
            joint_out = process_joint_tuplet_bayesian(
                smiles,
                molecule,
                slab,
                ctx.calculator,
                preamble.ref_step,
                ts_model=ctx.ts_model,
                config=config,
                surface_type=ctx.surface_type,
                base_slab_for_frozen=ctx.freeze_ref,
                base_slab_for_sites=ctx.site_base,
                slab_energy_override=preamble.E_slab,
                symmetry_broken=preamble.symmetry_broken,
                bo_step_memory_in=(
                    _bo_transfer_memory_in(config, bo_state)
                    if bo_state is not None
                    else None
                ),
                conformers=conformers,
                conformer_energies=conformer_energies,
                skip_workload_autotune=True,
                site_context=step_site_context,
                debug_sites_step=step,
                topology_check=topology_check,
                activity_by_molecule=ctx.activity_by_molecule,
            )
            transfer_info = _require_bo_transfer_info(joint_out.transfer_info, molecule)
            if bo_state is not None:
                _commit_bo_memory_state(bo_state, joint_out.bo_memory, config=config)
        else:
            joint_out = screen_joint_tuplet_homogeneous(
                smiles=smiles,
                molecule_name=molecule,
                current_slab=slab,
                calculator=ctx.calculator,
                ref_step=preamble.ref_step,
                ts_model=ctx.ts_model,
                config=config,
                base_slab=ctx.freeze_ref,
                E_slab=preamble.E_slab,
                symmetry_broken=preamble.symmetry_broken,
                conformers=conformers,
                conformer_energies=conformer_energies,
                site_context=step_site_context,
                topology_check=topology_check,
                log_prefix=f"Saturation for {molecule} | step {step} | ",
                site_base=ctx.site_base,
                surface_type=ctx.surface_type,
            )

    succeeded_mols = {
        row.molecule for group in joint_out.valid_configs for row in group
    }
    for mol in active_molecules:
        if mol in joint_out.per_molecule_failures:
            _record_saturation_failure(
                ctx.failure_summary_out,
                mol,
                joint_out.per_molecule_failures[mol],
                clear_on_none=False,
            )
        elif mol in succeeded_mols:
            _record_saturation_failure(
                ctx.failure_summary_out,
                mol,
                None,
                clear_on_none=True,
            )
        elif joint_out.failure_summary is not None:
            _record_saturation_failure(
                ctx.failure_summary_out,
                mol,
                joint_out.failure_summary,
                clear_on_none=False,
            )
    if not joint_out.valid_configs:
        label = "Multi-mol saturation" if multi else f"for {active_molecules[0]}"
        logger.warning(
            "Step %d: no valid joint configs (%s); stopping saturation",
            step,
            label,
        )
        return None
    best, committed, ranked_group = commit_best_joint_config(
        joint_out.valid_configs,
        activity_by_molecule=ctx.activity_by_molecule,
        temperature=config.saturation_temperature,
        pressure=config.saturation_pressure,
    )
    assert best is not None
    return joint_out, best, committed, ranked_group, transfer_info


@dataclass(frozen=True)
class _SingleStepPayload:
    """Per-step bookkeeping for single-molecule saturation."""

    mol_results: list[ScreeningResult]
    transfer_info: BOTransferInfo | None


@dataclass(frozen=True)
class _MultiStepPayload:
    """Per-step bookkeeping for competitive multi-molecule saturation."""

    winning_molecule: str
    per_molecule_results: dict[str, list[ScreeningResult]]
    budgets: dict[str, int]
    transfer_by_molecule: dict[str, BOTransferInfo | None]


@dataclass(frozen=True)
class _StepScreenOutcome:
    """Result of one saturation step's screening phase."""

    best: ScreeningResult
    committed: list[ScreeningResult]
    ranked_group: list[ScreeningResult]
    payload: _SingleStepPayload | _MultiStepPayload


def _finalize_saturation_run_steps(
    ctx: _SaturationRunContext,
    *,
    steps: Sequence[SaturationStepResult | MultiMolSaturationStepResult],
    config: AdsorptionConfig,
    log_prefix: str,
    log_step_start: Callable[[int, int], None],
    make_log_label: Callable[[int], str],
    screen_step: Callable[
        [int, _SaturationStepPreamble, Substrate],
        _StepScreenOutcome | None,
    ],
    record_step: Callable[[int, int, _StepScreenOutcome], None],
) -> tuple[Atoms, int] | None:
    """Shared coverage loop; returns ``(final_atoms, n_sat)`` or ``None`` if empty."""
    current_slab = Substrate(ctx.initial_slab.copy(), material_type=ctx.material_type)
    reference_slab = ctx.site_base.copy()
    symmetry_broken = False
    reference_analyzer = SymmetryAnalyzer(
        reference_slab,
        symmetry_tolerance=config.symmetry_tolerance,
        mode=symmetry_mode_for_material(current_slab.material_type),
    )
    step = 0
    n_on_slab = 0
    while True:
        step += 1
        log_step_start(step, n_on_slab)

        preamble = _saturation_step_preamble(
            step=step,
            current_slab=current_slab,
            reference_slab_for_symmetry=reference_slab,
            symmetry_broken=symmetry_broken,
            calculator=ctx.calculator,
            ref=ctx.ref,
            config=config,
            log_label=make_log_label(step),
            reference_analyzer=reference_analyzer,
        )
        symmetry_broken = preamble.symmetry_broken

        outcome = screen_step(step, preamble, current_slab)
        if outcome is None:
            break

        record_step(step, n_on_slab, outcome)

        if outcome.committed:
            current_slab = _slab_after_saturation_step(
                outcome.committed[-1].atoms, current_slab.material_type
            )
        n_on_slab += len(outcome.committed)

        with log_prefix_context(log_prefix):
            if not outcome.committed:
                logger.info(
                    "slab saturated at step %d (no placements committed)",
                    step,
                )
                break
            if (
                config.saturation_max_steps is not None
                and step >= config.saturation_max_steps
            ):
                logger.info("reached max steps (%d)", config.saturation_max_steps)
                break

    if not steps:
        logger.warning(
            "%s failed at step 1; no row written "
            "(will retry on skip_existing=True resume)",
            log_prefix,
        )
        return None
    return current_slab.atoms.copy(), _n_at_saturation_from_steps(steps)


def _prepare_saturation_step_context(
    ctx: _SaturationRunContext,
    *,
    step: int,
    slab: Substrate,
    config: AdsorptionConfig,
    conformers: list[Atoms],
    smiles: str,
    symmetry_broken: bool,
    conformer_energies: list[float] | None = None,
) -> tuple[SiteContext, AdsorptionConfig]:
    """Resolve site catalog, autotune workload, and dump debug sites once per step."""
    slab_for_sites = _build_surface_reference_slab(
        slab.atoms, ctx.site_base, material_type=slab.material_type
    )
    step_site_context = site_context_for_sampling(
        slab_for_sites,
        config,
        material_type=slab.material_type,
        symmetry_broken=symmetry_broken,
        full_slab=slab.atoms,
    )
    step_config = _resolve_step_workload_config(
        config,
        bo_enabled=ctx.bo_enabled,
        ts_model=ctx.ts_model,
        conformers=conformers,
        slab_atoms=slab.atoms,
        slab_for_sites=slab_for_sites,
        smiles=smiles,
        base_slab_for_frozen=ctx.freeze_ref,
        symmetry_broken=symmetry_broken,
        material_type=slab.material_type,
        site_context=step_site_context,
        conformer_energies=conformer_energies,
    )
    _dump_debug_sites_if_enabled(
        slab_for_sites,
        step_site_context,
        step_config,
        ctx.surface_type,
        step=step,
    )
    return step_site_context, step_config


def _run_single_molecule_saturation(
    ctx: _SaturationRunContext,
    *,
    smiles: str,
    molecule: str,
    config: AdsorptionConfig,
) -> SaturationRunResult | None:
    """Coverage loop for one adsorbate until unbound or max steps."""
    temperature = config.saturation_temperature
    pressure = config.saturation_pressure
    packs = _resolve_conformer_packs_for_molecules(
        ctx, [smiles], [molecule], config=config, check_reference=False
    )
    if molecule not in packs:
        return None
    cached_conformers, cached_conformer_energies = packs[molecule]

    steps: list[SaturationStepResult] = []
    bo_state = _BoMemoryState()
    units_on_slab: list[str] = []

    def screen_step(
        step: int,
        preamble: _SaturationStepPreamble,
        slab: Substrate,
    ) -> _StepScreenOutcome | None:
        nonlocal config
        step_site_context, config = _prepare_saturation_step_context(
            ctx,
            step=step,
            slab=slab,
            config=config,
            conformers=cached_conformers,
            smiles=smiles,
            symmetry_broken=preamble.symmetry_broken,
            conformer_energies=cached_conformer_energies,
        )
        if config.saturation_molecules_per_step > 1:
            resolved_joint = _resolve_joint_tuplet_step(
                ctx,
                step=step,
                slab=slab,
                preamble=preamble,
                config=config,
                step_site_context=step_site_context,
                active_molecules=[molecule],
                active_smiles={molecule: smiles},
                conformer_cache=packs,
                reference_unit_smiles=list(units_on_slab),
                bo_state=bo_state,
                multi=False,
            )
            if resolved_joint is None:
                return None
            joint_out, best, committed, ranked_group, transfer_info = resolved_joint
            mol_results = joint_out.flat_results
        else:
            mol_results, transfer_info, new_memory = _screen_saturation_molecule(
                ctx,
                smiles=smiles,
                molecule_name=molecule,
                current_slab=slab,
                preamble=preamble,
                config=config,
                bo_state=bo_state if ctx.bo_enabled else None,
                reference_unit_smiles=[*units_on_slab, smiles],
                conformers=cached_conformers,
                conformer_energies=cached_conformer_energies,
                site_context=step_site_context,
                debug_sites_step=step,
            )
            if ctx.bo_enabled:
                _commit_bo_memory_state(bo_state, new_memory, config=config)

            if not mol_results:
                logger.warning(
                    "Step %d: no valid placements for %s "
                    "(including after topology rearrangement guard); stopping saturation",
                    step,
                    molecule,
                )
                return None

            best, committed, ranked_group = _commit_sequential_step(
                mol_results,
                activity_by_molecule=ctx.activity_by_molecule,
                temperature=temperature,
                pressure=pressure,
            )
        return _StepScreenOutcome(
            best=best,
            committed=committed,
            ranked_group=ranked_group,
            payload=_SingleStepPayload(
                mol_results=mol_results,
                transfer_info=transfer_info,
            ),
        )

    def record_step(step: int, n_on_slab: int, outcome: _StepScreenOutcome) -> None:
        payload = outcome.payload
        assert isinstance(payload, _SingleStepPayload)
        steps.append(
            SaturationStepResult(
                step=step,
                molecule=molecule,
                n_molecules_on_slab=n_on_slab,
                best_result=outcome.best,
                all_results=payload.mol_results,
                bo_transfer_enabled=bool(ctx.bo_enabled and config.bo.transfer.enabled),
                transfer=payload.transfer_info,
                n_added=len(outcome.committed),
                committed_results=outcome.committed,
            )
        )
        units_on_slab.extend([smiles] * len(outcome.committed))
        _log_step_ranking(
            step=step,
            committed=outcome.committed,
            pool_best=outcome.best,
            activity_by_molecule=ctx.activity_by_molecule,
            temperature=temperature,
            pressure=pressure,
            style="single",
            ranked_group=outcome.ranked_group,
        )

    finalized = _finalize_saturation_run_steps(
        ctx,
        steps=steps,
        config=config,
        log_prefix=f"Saturation for {molecule}",
        log_step_start=lambda step, n_on_slab: logger.info(
            "Saturation step %d for %s (n_molecules on slab: %d)",
            step,
            molecule,
            n_on_slab,
        ),
        make_log_label=lambda step: f"Saturation step {step} for {molecule}",
        screen_step=screen_step,
        record_step=record_step,
    )
    if finalized is None:
        return None
    final_atoms, n_sat = finalized
    return SaturationRunResult(
        molecule=molecule,
        steps=steps,
        n_molecules_at_saturation=n_sat,
        final_slab_atoms=final_atoms,
    )


def _validate_multi_mol_bo_tuplet(bo_enabled: bool, config: AdsorptionConfig) -> None:
    if bo_enabled and int(config.saturation_molecules_per_step) > 1:
        raise ValueError(
            "Joint n-tuplet Bayesian screening is single-species only; "
            "multi_molecule_saturation with saturation_molecules_per_step > 1 "
            "cannot use bo_enabled=True"
        )


def _run_multi_molecule_saturation(
    ctx: _SaturationRunContext,
    *,
    smiles_list: list[str],
    molecules: list[str],
    config: AdsorptionConfig,
) -> MultiMolSaturationRunResult | None:
    """Run a competitive multi-molecule saturation loop."""
    _validate_multi_mol_bo_tuplet(ctx.bo_enabled, config)
    temperature = config.saturation_temperature
    pressure = config.saturation_pressure
    conformer_cache = _resolve_conformer_packs_for_molecules(
        ctx, smiles_list, molecules, config=config, check_reference=True
    )
    active_smiles = {
        mol: smi
        for smi, mol in zip(smiles_list, molecules, strict=True)
        if mol in conformer_cache
    }
    active_molecules = list(active_smiles)

    if not active_molecules:
        logger.warning(
            "Multi-mol saturation: no molecules with valid references/conformers; aborting"
        )
        return None

    logger.info(
        "Multi-mol saturation: %d active molecules %s",
        len(active_molecules),
        active_molecules,
    )

    largest_mol = max(active_molecules, key=lambda m: len(conformer_cache[m][0][0]))
    steps: list[MultiMolSaturationStepResult] = []
    molecule_counts: dict[str, int] = {mol: 0 for mol in molecules}
    bo_states: dict[str, _BoMemoryState] = {
        mol: _BoMemoryState() for mol in active_molecules
    }

    def screen_step(
        step: int,
        preamble: _SaturationStepPreamble,
        slab: Substrate,
    ) -> _StepScreenOutcome | None:
        nonlocal config
        largest_conformers, largest_conformer_energies = conformer_cache[largest_mol]
        shared_site_context, step_config = _prepare_saturation_step_context(
            ctx,
            step=step,
            slab=slab,
            config=config,
            conformers=largest_conformers,
            smiles=active_smiles[largest_mol],
            symmetry_broken=preamble.symmetry_broken,
            conformer_energies=largest_conformer_energies,
        )
        config = step_config

        num_placements = require_num_placements(step_config, "before saturation steps")
        per_molecule_results: dict[str, list[ScreeningResult]] = {
            mol: [] for mol in active_molecules
        }
        per_molecule_bo_transfer: dict[str, BOTransferInfo | None] = {
            mol: None for mol in active_molecules
        }
        new_bo_memory_raw: dict[str, BOStepMemory | None] = {
            mol: None for mol in active_molecules
        }

        if step_config.saturation_molecules_per_step > 1:
            ref_units = _reference_smiles_units_multi_molecule(
                active_molecules, active_smiles, molecule_counts, pending_additions={}
            )
            resolved_joint = _resolve_joint_tuplet_step(
                ctx,
                step=step,
                slab=slab,
                preamble=preamble,
                config=step_config,
                step_site_context=shared_site_context,
                active_molecules=active_molecules,
                active_smiles=active_smiles,
                conformer_cache=conformer_cache,
                reference_unit_smiles=ref_units,
                multi=True,
            )
            if resolved_joint is None:
                return None
            joint_out, best_overall, committed, ranked_group, _ = resolved_joint
            for row in joint_out.flat_results:
                per_molecule_results[row.molecule].append(row)
            slots = joint_out.slots_by_molecule or {}
            slot_budgets = {mol: int(slots.get(mol, 0)) for mol in active_molecules}
            logger.info(
                "Step %d joint slot budgets: %s (num_placements=%d joint configs)",
                step,
                slot_budgets,
                num_placements,
            )
            return _StepScreenOutcome(
                best=best_overall,
                committed=committed,
                ranked_group=ranked_group,
                payload=_MultiStepPayload(
                    winning_molecule=joint_winning_molecule_label(
                        committed or ranked_group
                    ),
                    per_molecule_results=per_molecule_results,
                    budgets=slot_budgets,
                    transfer_by_molecule=per_molecule_bo_transfer,
                ),
            )

        step_complexities: dict[str, float] = {
            mol: estimate_conformer_count(conformer_cache[mol][0])
            for mol in active_molecules
        }
        budgets = distribute_placement_budget(step_complexities, num_placements)
        funded = {mol: count for mol, count in budgets.items() if count > 0}
        bo_init_budgets: dict[str, int] = {}
        bo_batch_budgets: dict[str, int] = {}
        if ctx.bo_enabled and funded:
            funded_complexities = {mol: step_complexities[mol] for mol in funded}
            if step_config.bo.initial_random is not None:
                bo_init_budgets = distribute_placement_budget(
                    funded_complexities,
                    step_config.bo.initial_random,
                )
            if step_config.bo.batch_size is not None:
                bo_batch_budgets = distribute_placement_budget(
                    funded_complexities,
                    step_config.bo.batch_size,
                )
        logger.info(
            "Step %d placement budgets: %s (complexities: %s)",
            step,
            funded,
            {m: round(c) for m, c in step_complexities.items()},
        )

        for mol in active_molecules:
            if mol not in funded:
                logger.warning(
                    "Step %d | %s: omitted from placement budget "
                    "(budget smaller than molecule count); skipping",
                    step,
                    mol,
                )
                continue
            mol_bo = (
                replace(
                    step_config.bo,
                    initial_random=(
                        max(1, bo_init_budgets.get(mol, 1))
                        if step_config.bo.initial_random is not None
                        else None
                    ),
                    batch_size=(
                        max(1, bo_batch_budgets.get(mol, 1))
                        if step_config.bo.batch_size is not None
                        else None
                    ),
                )
                if ctx.bo_enabled
                else step_config.bo
            )
            mol_config = replace(step_config, num_placements=funded[mol], bo=mol_bo)

            resolved, transfer_info, new_memory = _screen_saturation_molecule(
                ctx,
                smiles=active_smiles[mol],
                molecule_name=mol,
                current_slab=slab,
                preamble=preamble,
                config=mol_config,
                bo_state=bo_states[mol] if ctx.bo_enabled else None,
                reference_unit_smiles=_reference_smiles_units_multi_molecule(
                    active_molecules,
                    active_smiles,
                    molecule_counts,
                    mol,
                ),
                conformers=conformer_cache[mol][0],
                conformer_energies=conformer_cache[mol][1],
                site_context=shared_site_context,
            )
            per_molecule_bo_transfer[mol] = transfer_info
            new_bo_memory_raw[mol] = new_memory
            per_molecule_results[mol] = resolved
            if resolved:
                best_mol = min(
                    resolved,
                    key=_omega_sort_key(
                        ctx.activity_by_molecule, temperature, pressure
                    ),
                )
                logger.info(
                    "Step %d | %s: best Ω = %.4f eV (E_ads = %.4f eV, %d results)",
                    step,
                    mol,
                    _omega(best_mol, ctx.activity_by_molecule, temperature, pressure),
                    best_mol.energy_adsorption,
                    len(resolved),
                )
            else:
                logger.warning("Step %d | %s: no valid placements", step, mol)

        if ctx.bo_enabled:
            _validate_distinct_bo_memories(
                new_bo_memory_raw, stage=f"step {step} output"
            )
            for mol in active_molecules:
                _commit_bo_memory_state(
                    bo_states[mol], new_bo_memory_raw.get(mol), config=config
                )

        if not any(per_molecule_results.values()):
            logger.warning(
                "Multi-mol saturation step %d: no valid placements for any molecule "
                "(including after topology rearrangement guard); stopping",
                step,
            )
            return None

        all_results_flat = [
            r for results in per_molecule_results.values() for r in results
        ]
        best_overall, committed, ranked_group = _commit_sequential_step(
            all_results_flat,
            activity_by_molecule=ctx.activity_by_molecule,
            temperature=temperature,
            pressure=pressure,
        )
        return _StepScreenOutcome(
            best=best_overall,
            committed=committed,
            ranked_group=ranked_group,
            payload=_MultiStepPayload(
                winning_molecule=best_overall.molecule,
                per_molecule_results=per_molecule_results,
                budgets=dict(funded),
                transfer_by_molecule=per_molecule_bo_transfer,
            ),
        )

    def record_step(step: int, n_on_slab: int, outcome: _StepScreenOutcome) -> None:
        payload = outcome.payload
        assert isinstance(payload, _MultiStepPayload)
        committed = outcome.committed
        steps.append(
            MultiMolSaturationStepResult(
                step=step,
                winning_molecule=payload.winning_molecule,
                n_molecules_on_slab=n_on_slab,
                best_result=outcome.best,
                per_molecule_results=payload.per_molecule_results,
                per_molecule_budgets=payload.budgets,
                bo_transfer_enabled=bool(ctx.bo_enabled and config.bo.transfer.enabled),
                transfer_by_molecule=dict(payload.transfer_by_molecule),
                n_added=len(committed),
                committed_results=committed,
            )
        )
        for molecule_name, count in Counter(p.molecule for p in committed).items():
            molecule_counts[molecule_name] += count
        _log_step_ranking(
            step=step,
            committed=committed,
            pool_best=outcome.best,
            activity_by_molecule=ctx.activity_by_molecule,
            temperature=temperature,
            pressure=pressure,
            style="multi",
            winning_molecule=payload.winning_molecule,
            ranked_group=outcome.ranked_group,
        )

    finalized = _finalize_saturation_run_steps(
        ctx,
        steps=steps,
        config=config,
        log_prefix="Multi-mol saturation",
        log_step_start=lambda step, n_on_slab: logger.info(
            "Multi-mol saturation step %d (molecules on slab: %d)",
            step,
            n_on_slab,
        ),
        make_log_label=lambda step: f"Multi-mol saturation step {step}",
        screen_step=screen_step,
        record_step=record_step,
    )
    if finalized is None:
        return None
    final_atoms, n_sat = finalized
    return MultiMolSaturationRunResult(
        molecules=molecules,
        steps=steps,
        n_molecules_at_saturation=n_sat,
        final_slab_atoms=final_atoms,
        molecule_counts=molecule_counts,
    )


def run_saturation_screening(
    substrate: Substrate,
    molecules: list[tuple[str, str]] | tuple[str, str] | str,
    config: AdsorptionConfig,
    surface_type: str = "manual",
    skip_existing: bool = True,
    failure_summary_out: dict[str, FailureSummary] | None = None,
    run_metadata_out: dict[str, Any] | None = None,
    *,
    bo_enabled: bool = False,
    process_kwargs: dict[str, Any] | None = None,
) -> list[SaturationRunResult] | list[MultiMolSaturationRunResult]:
    """Sequential saturation until ranking energy Ω ≥ 0 (E_ads at SATP).

    Parameters
    ----------
    substrate
        Prepared :class:`~metalsurfer.surface_prep.Substrate`.
    molecules
        In-memory ``(smiles, name)`` list/tuple or path to a two-column CSV.
    config
        Adsorption configuration. Optional ``saturation_temperature`` /
        ``saturation_pressure`` / ``saturation_activities`` /
        ``saturation_omega_shift`` shift ranking via Ω.
    surface_type
        Surface type label.
    skip_existing
        Whether to skip molecules with existing results.
    failure_summary_out
        Optional per-molecule failure summaries
        (``{molecule_name: summary_dict}``).
    run_metadata_out
        Optional dict to populate with run metadata.
    bo_enabled
        When True, each step uses Bayesian placement selection. Prefer
        :func:`~metalsurfer.run_saturation_bo` at the campaign layer.
    process_kwargs
        Optional saturation overrides. Recognized keys:

        - ``base_slab_for_sites_n`` (int): site/occupancy prefix length
        - ``base_slab_for_sites`` (Atoms): site/occupancy prefix
        - ``base_slab_for_frozen`` (Atoms): freeze override; also sets the
          site cut when no site-cut key is provided

        Freeze defaults to the prepared covered substrate. Site cut defaults
        to the full prepared substrate (bare-slab parity).

    Notes
    -----
    With ``saturation_molecules_per_step > 1``, each step screens joint
    configs of exactly that many adsorbates relaxed together (see
    ``workflow/joint_tuplet.py``).
    """
    t_run_start = time.perf_counter()

    with log_context(surface_type=surface_type, seed=config.seed):
        all_pairs, load_status, _molecules_source = _normalize_molecules_input(
            molecules,
            skip_existing=False,
            surface_type=surface_type,
            skip_saturation_file=False,
            multi_molecule_saturation=config.multi_molecule_saturation,
        )
        all_molecule_names = [name for _, name in all_pairs]
        if skip_existing and all_pairs:
            rem_names, rem_smiles, load_status = _select_molecules_for_processing(
                all_molecules=all_molecule_names,
                all_smiles=[smi for smi, _ in all_pairs],
                skip_existing=True,
                skip_saturation_file=True,
                results_dir=results_dir_or_manual(surface_type),
                multi_molecule_saturation=config.multi_molecule_saturation,
            )
            molecule_pairs = list(zip(rem_smiles, rem_names, strict=True))
        else:
            molecule_pairs = all_pairs
        if empty_worklist_early_exit(
            molecule_pairs,
            load_status,
            surface_type=surface_type,
            listed_csv_name=SATURATION_SUMMARY_CSV,
        ):
            return []

        if config.multi_molecule_saturation and len(molecule_pairs) > 1:
            _validate_multi_mol_bo_tuplet(bo_enabled, config)
        activity_by_molecule = resolve_saturation_activities(
            all_molecule_names,
            config.saturation_activities,
            omega_shifts=config.saturation_omega_shift,
            temperature=config.saturation_temperature,
        )
        bootstrap = _bootstrap_screening_run(substrate, molecule_pairs, config)
        slab = bootstrap.slab
        slab_refs = resolve_saturation_slab_refs(slab.atoms.copy(), process_kwargs)
        run_ctx = _SaturationRunContext(
            initial_slab=slab_refs.initial_slab,
            site_base=slab_refs.site_base,
            freeze_ref=slab_refs.freeze_ref,
            calculator=bootstrap.calculator,
            ts_model=bootstrap.ts_model,
            ref=bootstrap.ref,
            surface_type=surface_type,
            failure_summary_out=failure_summary_out,
            process_fn=process_molecule_bayesian if bo_enabled else process_molecule,
            bo_enabled=bo_enabled,
            activity_by_molecule=activity_by_molecule,
            material_type=slab.material_type,
        )
        t_ref_s = bootstrap.t_ref_s
        smiles_list = [smiles for smiles, _ in molecule_pairs]
        molecule_names = [name for _, name in molecule_pairs]

        all_saturation_results: (
            list[SaturationRunResult] | list[MultiMolSaturationRunResult]
        )
        if config.multi_molecule_saturation and len(molecule_names) > 1:
            logger.info(
                "Multi-molecule saturation enabled: %d molecules competing per step",
                len(molecule_names),
            )
            multi_result = _run_multi_molecule_saturation(
                run_ctx,
                smiles_list=smiles_list,
                molecules=molecule_names,
                config=config,
            )
            all_saturation_results = [multi_result] if multi_result is not None else []
        else:
            single_results: list[SaturationRunResult] = []
            for smi, mol in zip(smiles_list, molecule_names, strict=True):
                if bootstrap.ref.get_molecule_energy(mol) is None:
                    failure = _missing_molecule_reference(mol, config)
                    _record_saturation_failure(failure_summary_out, mol, failure)
                    continue

                run_result = _run_single_molecule_saturation(
                    run_ctx, smiles=smi, molecule=mol, config=config
                )
                if run_result is not None:
                    single_results.append(run_result)
            all_saturation_results = single_results

    t_run_total = time.perf_counter() - t_run_start
    total_steps = sum(len(sr.steps) for sr in all_saturation_results)
    per_step_n = max(1, int(config.saturation_molecules_per_step))
    total_configs = sum(
        (
            sum(len(r) for r in s.per_molecule_results.values())
            if isinstance(s, MultiMolSaturationStepResult)
            else len(s.all_results)
        )
        // per_step_n
        for sr in all_saturation_results
        for s in sr.steps
    )
    logger.info(
        "Saturation screening complete: %d molecules, %d total steps, %.1fs",
        len(molecule_names),
        total_steps,
        t_run_total,
    )
    if run_metadata_out is not None:
        run_metadata_out.update(
            molecules=list(molecule_names),
            n_molecules=len(molecule_names),
            total_configs=total_configs,
            t_ref_s=t_ref_s,
            t_total_s=t_run_total,
        )
    return all_saturation_results
