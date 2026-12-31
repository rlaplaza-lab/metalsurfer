"""Reference-energy setup helpers for workflow orchestration."""

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import CalculatorError, PropertyNotImplementedError
from ase.optimize import LBFGS

from .._logging import warn_once
from .._numeric_defaults import DEFAULT_ZERO_SLAB_ENERGY_EPS_EV
from ..config import AdsorptionConfig
from ..conformers import (
    create_conformers_from_smiles,
    remove_duplicate_conformers,
)
from ..exceptions import OptimizationError
from ..models import ReferenceEnergies
from ..optimization import (
    TorchSimCalculator,
    clear_autobatcher_cache,
    optimize_isolated_molecules_batched,
)
from ..optimization._model import fairchem_backbone
from ..surface_prep import Substrate
from .shared import _compute_slab_energy

logger = logging.getLogger(__name__)


def _lookup_atom_ref(
    atom_refs: object,
    task_name: str,
    atomic_number: int,
    charge: int = 0,
) -> float | None:
    """Return a UMA isolated-atom energy (eV), or ``None`` if untabulated.

    Mirrors FairChem ``FAIRChemCalculator._get_single_atom_energies``:
    nested ``{Z: {charge: E}}`` (omol) or a list/sequence indexed by Z.
    ``oc25`` shares the OC20 catalysis table (no ``oc25`` key in the YAML).
    """
    if not isinstance(atom_refs, Mapping):
        return None
    stem = str(task_name).removesuffix("_elem_refs")
    aliased_oc25 = stem == "oc25"
    if aliased_oc25:
        stem = "oc20"
    if (table := atom_refs.get(stem)) is None and (
        table := atom_refs.get(f"{stem}_elem_refs")
    ) is None:
        return None
    if aliased_oc25:
        warn_once(
            logger,
            "uma_atom_ref_oc25",
            "UMA oc25 isolated-atom refs are not tabulated; using oc20 atom_refs",
        )
    z = int(atomic_number)
    energy: Any = None
    if isinstance(table, Mapping):
        entry = table.get(z)
        energy = entry.get(int(charge)) if isinstance(entry, Mapping) else entry
    elif isinstance(table, Sequence) and not isinstance(table, (str, bytes)):
        energy = table[z] if 0 <= z < len(table) else None
    if energy is None:
        return None
    try:
        value = float(energy)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _resolve_fairchem_atom_refs(
    ts_model: object, calculator: object
) -> tuple[object, bool]:
    """Return ``(atom_refs, has_fairchem_backbone)`` from a single backbone walk."""
    calc_model = (
        getattr(calculator, "_model", None)
        if isinstance(calculator, TorchSimCalculator)
        or "_model" in getattr(calculator, "__dict__", {})
        else None
    )
    has_backbone = False
    for obj in (ts_model, calc_model):
        backbone = fairchem_backbone(obj)
        if backbone is None:
            continue
        has_backbone = True
        refs = getattr(getattr(backbone, "predictor", None), "atom_refs", None)
        if refs is not None:
            return refs, True
    return None, has_backbone


def _optimize_isolated_conformers_ase(
    conformers: Sequence[Atoms],
    calculator,
    *,
    fmax: float,
    steps: int,
) -> list[tuple[Atoms, float] | None]:
    """Relax isolated conformers with a non-TorchSim ASE calculator."""
    impl_props = getattr(calculator, "implemented_properties", None)
    supports_forces = impl_props is None or "forces" in impl_props
    results: list[tuple[Atoms, float] | None] = []
    for idx, conf in enumerate(conformers):
        atoms = conf.copy()
        if not np.all(np.isfinite(atoms.get_positions())):
            results.append(None)
            continue
        atoms.calc = calculator
        try:
            if supports_forces:
                try:
                    LBFGS(atoms, logfile=cast(Any, None)).run(
                        fmax=float(fmax), steps=int(steps)
                    )
                except PropertyNotImplementedError:
                    logger.debug(
                        "Calculator %s does not implement forces; using static "
                        "energy for conformer %d",
                        type(calculator).__name__,
                        idx,
                    )
            energy = float(atoms.get_potential_energy())
            if not math.isfinite(energy) or not np.all(
                np.isfinite(atoms.get_positions())
            ):
                results.append(None)
                continue
            out_atoms = atoms.copy()
            out_atoms.calc = None
            results.append((out_atoms, energy))
        except (
            CalculatorError,
            OptimizationError,
            RuntimeError,
            ValueError,
            OSError,
        ) as exc:
            logger.warning(
                "ASE isolated conformer %d relaxation failed: %s",
                idx,
                exc,
            )
            results.append(None)
        finally:
            atoms.calc = None
    return results


def _fail_or_warn_reference(
    msg: str, config: AdsorptionConfig, *, warn_suffix: str = ""
) -> None:
    """Raise :class:`OptimizationError` if hard-fail is configured, else warn."""
    if config.fail_on_conformer_failure or config.fail_on_missing_reference:
        raise OptimizationError(msg)
    logger.warning("%s%s", msg, warn_suffix)


def _resolve_single_atom_reference(
    mol_name: str,
    atoms0: Atoms,
    *,
    atom_refs: Any,
    has_fairchem_backbone: bool,
    calculator: Any,
    config: AdsorptionConfig,
) -> tuple[float, str] | None:
    """Resolve isolated single-atom reference energy via UMA ``atom_refs`` or calculator."""
    z = int(atoms0.get_atomic_numbers()[0])
    energy = _lookup_atom_ref(
        atom_refs,
        config.task_name,
        z,
        int(atoms0.info.get("charge") or 0),
    )
    source = "UMA atom_refs"
    reason = f"No UMA isolated-atom energy for {mol_name} (Z={z})"
    if (
        energy is None
        and atom_refs is None
        and not has_fairchem_backbone
        and calculator is not None
    ):
        try:
            single_atom = atoms0.copy()
            single_atom.calc = calculator
            candidate = float(single_atom.get_potential_energy())
            if math.isfinite(candidate):
                energy, source = candidate, "calculator"
            else:
                reason = (
                    f"Non-finite single-atom calculator energy for "
                    f"{mol_name} (Z={z}): {candidate}"
                )
        except (
            CalculatorError,
            OptimizationError,
            RuntimeError,
            ValueError,
            OSError,
        ) as exc:
            reason = (
                f"Single-atom calculator evaluation failed for "
                f"{mol_name} (Z={z}): {exc}"
            )
            logger.warning("%s", reason)
    if energy is None:
        _fail_or_warn_reference(reason, config, warn_suffix="; omitting molecule")
        return None
    return energy, source


def _optimize_multi_atom_references(
    multi_atom_mols_by_smiles: dict[str, list[str]],
    raw_by_smiles: dict[str, tuple[list[Atoms], list[float]] | None],
    calculator: Any,
    resolved_ts_model: Any,
    config: AdsorptionConfig,
) -> dict[str, list[tuple[Atoms, float] | None]]:
    """Optimize isolated multi-atom conformer packs via TorchSim batch or ASE."""
    if not multi_atom_mols_by_smiles:
        return {}
    if resolved_ts_model is None:
        return {
            smi: _optimize_isolated_conformers_ase(
                raw_pack[0],
                calculator,
                fmax=config.fmax,
                steps=config.reference_optimization_steps,
            )
            for smi in multi_atom_mols_by_smiles
            if (raw_pack := raw_by_smiles[smi]) is not None
        }
    batched_conformers: list[Atoms] = []
    slices: list[tuple[str, int, int]] = []
    for smi in multi_atom_mols_by_smiles:
        if (raw_pack := raw_by_smiles[smi]) is not None:
            start = len(batched_conformers)
            batched_conformers.extend(raw_pack[0])
            slices.append((smi, start, len(batched_conformers)))
    batched_opt = optimize_isolated_molecules_batched(
        batched_conformers,
        resolved_ts_model,
        fmax=config.fmax,
        steps=config.reference_optimization_steps,
        config=config,
    )
    if len(batched_opt) != len(batched_conformers):
        logger.warning(
            "Isolated molecule batch optimization returned %d results for %d "
            "conformers; mismatched batch, falling back per SMILES",
            len(batched_opt),
            len(batched_conformers),
        )
        return _optimize_multi_atom_references(
            multi_atom_mols_by_smiles, raw_by_smiles, calculator, None, config
        )
    return {smi: batched_opt[start:end] for smi, start, end in slices}


def calculate_reference_energies(
    slab: Substrate,
    calculator,
    molecules: list[str],
    smiles_list: list[str],
    ts_model=None,
    *,
    config: AdsorptionConfig,
) -> ReferenceEnergies:
    """Compute clean-slab and isolated-molecule energies.

    Parameters
    ----------
    slab
        Substrate container.
    calculator
        ASE calculator instance.
    molecules
        List of molecule names.
    smiles_list
        SMILES strings aligned with molecules.
    ts_model
        TorchSim model (optional).
    config
        Adsorption configuration.
    """
    resolved_ts_model = (
        calculator._model
        if ts_model is None and isinstance(calculator, TorchSimCalculator)
        else ts_model
    )
    slab_energy = _compute_slab_energy(slab.atoms, calculator, label="reference slab")
    if not np.isfinite(slab_energy):
        raise OptimizationError(
            f"Clean slab energy is not finite: {slab_energy}. "
            "The calculator may have failed; check GPU stability and model output."
        )
    if abs(slab_energy) < DEFAULT_ZERO_SLAB_ENERGY_EPS_EV:
        raise OptimizationError(
            f"Clean slab energy is effectively zero ({slab_energy:.6e} eV). "
            "A real slab cannot have zero energy; the calculator likely returned "
            "a default. Check that the ML model produced valid output."
        )
    logger.info("Clean slab energy: %.4f eV", slab_energy)

    molecule_energies: dict[str, float] = {}
    conformer_packs: dict[str, tuple[list[Atoms], list[float]]] = {}
    atom_refs, has_fairchem_backbone = _resolve_fairchem_atom_refs(
        resolved_ts_model, calculator
    )
    raw_by_smiles: dict[str, tuple[list[Atoms], list[float]] | None] = {}
    multi_atom_mols_by_smiles: dict[str, list[str]] = {}

    for mol_name, smiles in zip(molecules, smiles_list, strict=True):
        logger.info("Calculating isolated %s energy", mol_name)
        if smiles not in raw_by_smiles:
            raw_by_smiles[smiles] = create_conformers_from_smiles(
                smiles,
                calculator=calculator,
                config=config,
                ts_model=resolved_ts_model,
            )
        result = raw_by_smiles[smiles]
        if result is None:
            _fail_or_warn_reference(
                f"Could not create {mol_name} from SMILES: {smiles}", config
            )
            continue
        conformers, _ = result
        if conformers and len(conformers[0]) == 1:
            resolved = _resolve_single_atom_reference(
                mol_name,
                conformers[0],
                atom_refs=atom_refs,
                has_fairchem_backbone=has_fairchem_backbone,
                calculator=calculator,
                config=config,
            )
            if resolved is None:
                continue
            energy, source = resolved
            conformer_packs[mol_name] = (
                [conf.copy() for conf in conformers],
                [energy] * len(conformers),
            )
            molecule_energies[mol_name] = energy
            logger.info("%s isolated energy: %.4f eV (%s)", mol_name, energy, source)
            continue
        multi_atom_mols_by_smiles.setdefault(smiles, []).append(mol_name)

    opt_by_smiles = _optimize_multi_atom_references(
        multi_atom_mols_by_smiles,
        raw_by_smiles,
        calculator,
        resolved_ts_model,
        config,
    )

    for smiles, mol_names in multi_atom_mols_by_smiles.items():
        finite_opt = [
            (item[0], float(item[1]))
            for item in opt_by_smiles.get(smiles, [])
            if item is not None
            and math.isfinite(float(item[1]))
            and bool(np.all(np.isfinite(item[0].get_positions())))
        ]
        finite_opt.sort(key=lambda item: item[1])
        dedup_confs = [atoms for atoms, _ in finite_opt]
        dedup_energies = [e for _, e in finite_opt]
        if dedup_confs:
            dedup_confs, dedup_energies = remove_duplicate_conformers(
                dedup_confs,
                dedup_energies,
                distance_threshold=float(config.rmsd_dedup_threshold),
                energy_threshold=float(config.energy_dedup_threshold),
            )
        if not dedup_energies:
            for mol_name in mol_names:
                _fail_or_warn_reference(
                    f"Failed to optimise any conformers for {mol_name}", config
                )
            continue
        best_e = float(dedup_energies[0])
        for idx, mol_name in enumerate(mol_names):
            conformer_packs[mol_name] = (
                list(dedup_confs)
                if idx == 0
                else [atoms.copy() for atoms in dedup_confs],
                list(dedup_energies),
            )
            molecule_energies[mol_name] = best_e
            logger.info(
                "%s isolated energy: %.4f eV (%d unique relaxed conformer(s))",
                mol_name,
                best_e,
                len(dedup_confs),
            )

    # Model/substrate boundary: the reference stage is done, so drop cached
    # autobatchers and drain CUDA allocations before later stages.
    clear_autobatcher_cache(drain_cuda=True)
    return ReferenceEnergies(
        slab_energy=slab_energy,
        molecule_energies=molecule_energies,
        conformer_packs=conformer_packs,
    )
