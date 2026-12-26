"""Reference-energy setup helpers for workflow orchestration."""

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import CalculatorError

from .._logging import warn_once
from .._numeric_defaults import DEFAULT_ZERO_SLAB_ENERGY_EPS_EV
from ..config import AdsorptionConfig
from ..conformers import (
    create_conformers_from_smiles,
    is_single_atom_pack,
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
    table = atom_refs.get(stem)
    if table is None:
        table = atom_refs.get(f"{stem}_elem_refs")
    if table is None:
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


def _calculator_model(calculator: object) -> object:
    if isinstance(calculator, TorchSimCalculator) or "_model" in getattr(
        calculator, "__dict__", {}
    ):
        return getattr(calculator, "_model", None)
    return None


def _resolve_fairchem_atom_refs(
    ts_model: object, calculator: object
) -> tuple[object, bool]:
    """Return ``(atom_refs, has_fairchem_backbone)`` from a single backbone walk."""
    has_backbone = False
    for obj in (ts_model, _calculator_model(calculator)):
        backbone = fairchem_backbone(obj)
        if backbone is None:
            continue
        has_backbone = True
        refs = getattr(getattr(backbone, "predictor", None), "atom_refs", None)
        if refs is not None:
            return refs, True
    return None, has_backbone


def _predictor_atom_refs(ts_model: object, calculator: object) -> object:
    refs, _ = _resolve_fairchem_atom_refs(ts_model, calculator)
    return refs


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
        if smiles in raw_by_smiles:
            result = raw_by_smiles[smiles]
        else:
            result = create_conformers_from_smiles(
                smiles,
                calculator=calculator,
                config=config,
                ts_model=resolved_ts_model,
            )
            raw_by_smiles[smiles] = result
        if result is None:
            msg = f"Could not create {mol_name} from SMILES: {smiles}"
            if config.fail_on_conformer_failure or config.fail_on_missing_reference:
                raise OptimizationError(msg)
            logger.warning("%s", msg)
            continue
        conformers, _conformer_energies = result
        if is_single_atom_pack(conformers):
            atoms0 = conformers[0]
            z = int(atoms0.get_atomic_numbers()[0])
            energy = _lookup_atom_ref(
                atom_refs,
                config.task_name,
                z,
                int(atoms0.info.get("charge") or 0),
            )
            source = "UMA atom_refs"
            single_atom_reason = f"No UMA isolated-atom energy for {mol_name} (Z={z})"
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
                        energy = candidate
                        source = "calculator"
                    else:
                        single_atom_reason = (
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
                    single_atom_reason = (
                        f"Single-atom calculator evaluation failed for "
                        f"{mol_name} (Z={z}): {exc}"
                    )
                    logger.warning("%s", single_atom_reason)
            if energy is None:
                if config.fail_on_conformer_failure or config.fail_on_missing_reference:
                    raise OptimizationError(single_atom_reason)
                logger.warning("%s; omitting molecule", single_atom_reason)
                continue
            pack_energies = [energy] * len(conformers)
            conformer_packs[mol_name] = (
                [conf.copy() for conf in conformers],
                pack_energies,
            )
            molecule_energies[mol_name] = energy
            logger.info(
                "%s isolated energy: %.4f eV (%s)",
                mol_name,
                energy,
                source,
            )
            continue
        multi_atom_mols_by_smiles.setdefault(smiles, []).append(mol_name)

    opt_by_smiles: dict[str, list[tuple[Atoms, float] | None]] = {}
    if multi_atom_mols_by_smiles:
        if resolved_ts_model is None:
            for smiles in multi_atom_mols_by_smiles:
                raw_pack = raw_by_smiles[smiles]
                assert raw_pack is not None
                confs, conf_energies = raw_pack
                opt_by_smiles[smiles] = list(zip(confs, conf_energies, strict=True))
        else:
            batched_conformers: list[Atoms] = []
            slices: list[tuple[str, int, int]] = []
            for smiles in multi_atom_mols_by_smiles:
                raw_pack = raw_by_smiles[smiles]
                assert raw_pack is not None
                confs, _ = raw_pack
                start = len(batched_conformers)
                batched_conformers.extend(confs)
                slices.append((smiles, start, len(batched_conformers)))

            batched_opt = optimize_isolated_molecules_batched(
                batched_conformers,
                resolved_ts_model,
                fmax=config.fmax,
                steps=config.reference_optimization_steps,
                config=config,
            )
            if len(batched_opt) == len(batched_conformers):
                for smiles, start, end in slices:
                    opt_by_smiles[smiles] = batched_opt[start:end]
            else:
                logger.warning(
                    "Isolated molecule batch optimization returned %d results for %d "
                    "conformers; discarding mismatched batch",
                    len(batched_opt),
                    len(batched_conformers),
                )
                for smiles, _, _ in slices:
                    opt_by_smiles[smiles] = []

    for smiles, mol_names in multi_atom_mols_by_smiles.items():
        opt_results = opt_by_smiles.get(smiles, [])
        finite_opt = [
            (item[0], float(item[1]))
            for item in opt_results
            if item is not None
            and math.isfinite(float(item[1]))
            and bool(np.all(np.isfinite(item[0].get_positions())))
        ]
        if resolved_ts_model is not None and finite_opt:
            dedup_confs, dedup_energies = remove_duplicate_conformers(
                [atoms.copy() for atoms, _ in finite_opt],
                [e for _, e in finite_opt],
                distance_threshold=float(config.rmsd_dedup_threshold),
                energy_threshold=float(config.energy_dedup_threshold),
            )
        else:
            finite_opt.sort(key=lambda item: item[1])
            dedup_confs = [atoms.copy() for atoms, _ in finite_opt]
            dedup_energies = [e for _, e in finite_opt]
        if not dedup_energies:
            for mol_name in mol_names:
                msg = f"Failed to optimise any conformers for {mol_name}"
                if config.fail_on_conformer_failure or config.fail_on_missing_reference:
                    raise OptimizationError(msg)
                logger.warning("%s", msg)
            continue
        best_e = float(dedup_energies[0])
        for mol_name in mol_names:
            conformer_packs[mol_name] = (
                [atoms.copy() for atoms in dedup_confs],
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
