"""Core single-molecule workflow orchestration."""

import logging
import time

from ase import Atoms

from .._logging import log_context
from ..config import AdsorptionConfig
from ..models import (
    ReferenceEnergies,
    ScreeningResult,
)
from ..placement.site_context import SiteContext
from ..reporting import (
    FailureSummary,
    OptimizationFailure,
    PlacementFailure,
    ValidationFailure,
)
from ..surface_prep import Substrate
from .placement_fill import (
    fill_materialized_placements,
)
from .shared import (
    MoleculeScreenOutcome,
    ScreeningPrepareRequest,
    _failure_reason_counts,
    _finalize_screen_results,
    _maybe_write_initial_placements,
    _optimize_and_evaluate_placements,
    _prepare_molecule_screening,
    _summarize_failure_events,
    _unique_relaxed_message,
)

logger = logging.getLogger(__name__)


def process_molecule(
    smiles: str,
    molecule_name: str,
    slab: Substrate,
    calculator,
    reference_energies: ReferenceEnergies,
    ts_model=None,
    *,
    config: AdsorptionConfig,
    surface_type: str = "manual",
    reference_smiles: str | None = None,
    base_slab_for_frozen: Atoms | None = None,
    base_slab_for_sites: Atoms | None = None,
    slab_energy_override: float | None = None,
    symmetry_broken: bool = False,
    conformers: list[Atoms] | None = None,
    conformer_energies: list[float] | None = None,
    skip_workload_autotune: bool = False,
    site_context: SiteContext | None = None,
    debug_sites_step: int | None = None,
    expected_adsorbate_units: int | None = None,
    permanent_slab_len: int | None = None,
) -> MoleculeScreenOutcome:
    """Run the full placement-optimise-validate pipeline for one molecule.

    Parameters
    ----------
    smiles
        SMILES string of the molecule.
    molecule_name
        Human-readable molecule identifier.
    slab
        Substrate container.
    calculator
        ASE calculator instance.
    reference_energies
        Reference energies for slab and molecules.
    ts_model
        TorchSim model (optional).
    config
        Adsorption configuration (required).
    surface_type
        Surface type label.
    reference_smiles
        SMILES used for reference energy lookup.
    base_slab_for_frozen
        Base slab for freeze constraints.
    base_slab_for_sites
        Optional site/occupancy prefix (length defines the cut). When omitted,
        *base_slab_for_frozen* keeps the dual site+freeze role.
    slab_energy_override
        Override slab reference energy.
    symmetry_broken
        Whether symmetry is broken.
    conformers
        Pre-generated conformers (optional).
    conformer_energies
        Energies aligned with conformers (optional).
    skip_workload_autotune
        Whether to skip workload autotuning.
    site_context
        Pre-resolved site catalog (optional).
    debug_sites_step
        Saturation step index for ``debug_write_sites`` filenames (optional).
    expected_adsorbate_units
        Expected connected adsorbate component count for saturation topology
        filtering (optional).
    permanent_slab_len
        Atom count of the permanent substrate prefix when counting adsorbate
        components (optional; defaults to ``len(slab.atoms)``).
    """

    def _outcome(
        results: list[ScreeningResult], failure: FailureSummary | None
    ) -> MoleculeScreenOutcome:
        return MoleculeScreenOutcome(results=results, failure_summary=failure)

    with log_context(
        molecule=molecule_name,
        surface_type=surface_type,
        seed=config.seed,
    ):
        t_mol_start = time.perf_counter()
        logger.info("Processing molecule (SMILES: %s)", smiles)

        ctx, early_failure, reference_smiles = _prepare_molecule_screening(
            ScreeningPrepareRequest(
                smiles=smiles,
                molecule_name=molecule_name,
                slab=slab,
                calculator=calculator,
                reference_energies=reference_energies,
                ts_model=ts_model,
                config=config,
                base_slab_for_frozen=base_slab_for_frozen,
                base_slab_for_sites=base_slab_for_sites,
                slab_energy_override=slab_energy_override,
                symmetry_broken=symmetry_broken,
                bo_enabled=False,
                conformers=conformers,
                conformer_energies=conformer_energies,
                skip_workload_autotune=skip_workload_autotune,
                site_context=site_context,
                surface_type=surface_type,
                debug_sites_step=debug_sites_step,
                reference_smiles=reference_smiles,
            )
        )
        if ctx is None:
            return _outcome([], early_failure)

        t0 = time.perf_counter()
        fill = fill_materialized_placements(
            conformers=ctx.conformers,
            slab_for_sites=ctx.slab_for_sites,
            config=ctx.config,
            smiles=smiles,
            site_context=ctx.site_context,
            slab_atoms=ctx.slab.atoms,
            calculator=calculator,
            material_type=ctx.slab.material_type,
            conformer_energies=ctx.conformer_energies,
        )
        all_combined = fill.combined
        placement_ids = fill.placement_ids
        t_placement = time.perf_counter() - t0

        if ctx.config.placement_retry_enabled and fill.n_attempts > 1:
            logger.info(
                "Placement generation: %d attempts, %d/%d valid placements (%.2fs)",
                fill.n_attempts,
                len(all_combined),
                ctx.config.num_placements,
                t_placement,
            )
        else:
            logger.info(
                "Generated %d/%d valid initial placements (%.2fs)",
                len(all_combined),
                ctx.config.num_placements,
                t_placement,
            )
        _summarize_failure_events(
            fill.failures,
            label=f"{molecule_name} placement generation",
        )

        _maybe_write_initial_placements(
            all_combined,
            placement_ids,
            config=ctx.config,
            surface_type=surface_type,
            molecule_name=molecule_name,
        )

        if not all_combined:
            logger.warning("No valid placements")
            return _outcome(
                [],
                PlacementFailure(
                    n_placements_attempted=fill.n_specs_attempted,
                    n_initial_placements=0,
                    generation_failures=_failure_reason_counts(
                        fill.failures, stage="generation"
                    ),
                    n_retry_attempts=(
                        fill.n_attempts if ctx.config.placement_retry_enabled else None
                    ),
                ),
            )

        surface_prefix_atoms = len(ctx.slab_for_sites)
        if base_slab_for_frozen is not None:
            logger.info(
                "Saturation surface reference: full_slab_atoms=%d, "
                "surface_ref_atoms=%d, freeze_ref_atoms=%d",
                len(ctx.slab.atoms),
                surface_prefix_atoms,
                len(
                    ctx.effective_base_slab_for_frozen
                    if ctx.effective_base_slab_for_frozen is not None
                    else ctx.slab.atoms
                ),
            )

        t0 = time.perf_counter()
        results, validation_failure_events, n_optimization_failed = (
            _optimize_and_evaluate_placements(
                all_combined,
                placement_ids,
                fill.descriptors,
                slab=ctx.slab.atoms,
                ts_model=ts_model,
                config=ctx.config,
                material_type=ctx.slab.material_type,
                energies=(ctx.E_slab, ctx.E_mol),
                molecule_name=molecule_name,
                base_slab_for_frozen=ctx.effective_base_slab_for_frozen,
                surface_prefix_atoms=surface_prefix_atoms,
            )
        )
        t_optimization = time.perf_counter() - t0

        validation_failures = _failure_reason_counts(validation_failure_events)
        for result in results:
            logger.debug(
                "E_ads = %.4f eV, distance = %.2f A",
                result.energy_adsorption,
                result.distance,
            )

        _summarize_failure_events(
            validation_failure_events,
            label=f"{molecule_name} optimisation/validation",
        )

        if not results:
            logger.warning("No valid placements after validation")
            n_optimized = len(all_combined) - n_optimization_failed
            failure: FailureSummary
            if n_optimization_failed == len(all_combined):
                failure = OptimizationFailure(
                    n_placements_attempted=fill.n_specs_attempted,
                    n_initial_placements=len(all_combined),
                    n_optimized=n_optimized,
                    n_optimization_failed=n_optimization_failed,
                    validation_failures=validation_failures,
                )
            else:
                failure = ValidationFailure(
                    n_initial_placements=len(all_combined),
                    n_optimized=n_optimized,
                    n_optimization_failed=n_optimization_failed,
                    validation_failures=validation_failures,
                )
            return _outcome([], failure)

        results, t_filtering, filter_failure, duplicates = _finalize_screen_results(
            results,
            slab_atoms=ctx.slab.atoms,
            reference_smiles=reference_smiles,
            config=ctx.config,
            material_type=ctx.slab.material_type,
            surface_prefix_atoms=surface_prefix_atoms,
            expected_adsorbate_units=expected_adsorbate_units,
            permanent_slab_len=permanent_slab_len,
            already_desorption_checked=True,
        )

        t_mol_total = time.perf_counter() - t_mol_start
        uniqueness = _unique_relaxed_message(
            n_unique=len(results),
            n_collapsed=len(duplicates),
        )
        if results:
            e_min = min(r.energy_adsorption for r in results)
            e_max = max(r.energy_adsorption for r in results)
            uniqueness += f", E_ads [{e_min:.4f}, {e_max:.4f}] eV"
        logger.info(
            "sampled %d, %s | "
            "timing: conformers=%.2fs placement=%.2fs opt=%.2fs "
            "filter=%.2fs total=%.2fs",
            len(all_combined),
            uniqueness,
            ctx.t_conformers,
            t_placement,
            t_optimization,
            t_filtering,
            t_mol_total,
        )

        return _outcome(results, filter_failure)
