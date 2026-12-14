"""Reference-energy setup helpers for workflow orchestration."""

import logging
import math
from collections.abc import Mapping

import numpy as np
from ase import Atoms

from .._logging import warn_once
from .._messages import (
    could_not_create_from_smiles,
    failed_to_optimise_conformers,
)
from ..config import AdsorptionConfig
from ..conformers import create_conformers_from_smiles, is_single_atom_pack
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
    try:
        energy = table.get(z, {}).get(int(charge))
    except (AttributeError, TypeError):
        try:
            energy = table[z]
        except (IndexError, KeyError, TypeError):
            return None
    if energy is None:
        return None
    try:
        value = float(energy)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _predictor_atom_refs(ts_model: object, calculator: object) -> object:
    calc_model = (
        getattr(calculator, "_model", None)
        if isinstance(calculator, TorchSimCalculator)
        or "_model" in getattr(calculator, "__dict__", {})
        else None
    )
    for obj in (ts_model, calc_model):
        backbone = fairchem_backbone(obj)
        if backbone is None:
            continue
        refs = getattr(getattr(backbone, "predictor", None), "atom_refs", None)
        if refs is not None:
            return refs
    return None


def _attribute_partial_batch_by_symbols(
    opt_results: list[tuple[Atoms, float]],
    slices: list[tuple[str, int, int, tuple[str, ...]]],
) -> dict[str, list[tuple[Atoms, float]]] | None:
    """Map a partially dropped multi-SMILES batch back to SMILES when symbols are unique."""
    expected_symbols = [sym_tuple for _, _, _, sym_tuple in slices]
    if len(set(expected_symbols)) != len(expected_symbols):
        return None
    smiles_by_syms = {sym_tuple: smi for smi, _, _, sym_tuple in slices}
    order_by_syms = {sym_tuple: idx for idx, sym_tuple in enumerate(expected_symbols)}
    grouped: dict[str, list[tuple[Atoms, float]]] = {smi: [] for smi, _, _, _ in slices}
    max_counts = {smi: end - start for smi, start, end, _ in slices}
    last_order = -1
    for atoms, energy in opt_results:
        syms = tuple(atoms.get_chemical_symbols())
        order = order_by_syms.get(syms)
        if order is None or order < last_order:
            return None
        last_order = order
        smi = smiles_by_syms[syms]
        if len(grouped[smi]) >= max_counts[smi]:
            return None
        grouped[smi].append((atoms, energy))
    return grouped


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
    if abs(slab_energy) < 1e-6:
        raise OptimizationError(
            f"Clean slab energy is effectively zero ({slab_energy:.6e} eV). "
            "A real slab cannot have zero energy; the calculator likely returned "
            "a default. Check that the ML model produced valid output."
        )
    logger.info("Clean slab energy: %.4f eV", slab_energy)

    molecule_energies: dict[str, float] = {}
    conformer_packs: dict[str, tuple[list[Atoms], list[float]]] = {}
    atom_refs = _predictor_atom_refs(resolved_ts_model, calculator)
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
            if config.fail_on_conformer_failure:
                raise OptimizationError(could_not_create_from_smiles(mol_name, smiles))
            logger.warning("%s", could_not_create_from_smiles(mol_name, smiles))
            continue
        conformers, _conformer_energies = result
        if is_single_atom_pack(conformers):
            atoms0 = conformers[0]
            z = int(atoms0.get_atomic_numbers()[0])
            energy = _lookup_atom_ref(
                atom_refs,
                config.task_name,
                z,
                int(atoms0.info.get("charge", 0)),
            )
            if energy is None:
                reason = f"No UMA isolated-atom energy for {mol_name} (Z={z})"
                if config.fail_on_conformer_failure or config.fail_on_missing_reference:
                    raise OptimizationError(reason)
                logger.warning("%s; omitting molecule", reason)
                continue
            pack_energies = [energy] * len(conformers)
            conformer_packs[mol_name] = (
                [conf.copy() for conf in conformers],
                pack_energies,
            )
            molecule_energies[mol_name] = energy
            logger.info(
                "%s isolated energy: %.4f eV (UMA atom_refs)",
                mol_name,
                energy,
            )
            continue
        multi_atom_mols_by_smiles.setdefault(smiles, []).append(mol_name)

    opt_by_smiles: dict[str, list[tuple[Atoms, float]]] = {}
    if multi_atom_mols_by_smiles:
        if resolved_ts_model is None:
            for smiles in multi_atom_mols_by_smiles:
                raw_pack = raw_by_smiles[smiles]
                assert raw_pack is not None
                confs, conf_energies = raw_pack
                opt_by_smiles[smiles] = list(zip(confs, conf_energies, strict=True))
        elif len(multi_atom_mols_by_smiles) == 1:
            for smiles in multi_atom_mols_by_smiles:
                raw_pack = raw_by_smiles[smiles]
                assert raw_pack is not None
                confs, _ = raw_pack
                opt_by_smiles[smiles] = optimize_isolated_molecules_batched(
                    confs,
                    resolved_ts_model,
                    fmax=config.fmax,
                    steps=config.reference_optimization_steps,
                    config=config,
                )
        else:
            batched_conformers: list[Atoms] = []
            slices: list[tuple[str, int, int, tuple[str, ...]]] = []
            for smiles in multi_atom_mols_by_smiles:
                raw_pack = raw_by_smiles[smiles]
                assert raw_pack is not None
                confs, _ = raw_pack
                start = len(batched_conformers)
                batched_conformers.extend(confs)
                end = len(batched_conformers)
                sym_tuple = tuple(confs[0].get_chemical_symbols()) if confs else ()
                slices.append((smiles, start, end, sym_tuple))

            batched_opt = optimize_isolated_molecules_batched(
                batched_conformers,
                resolved_ts_model,
                fmax=config.fmax,
                steps=config.reference_optimization_steps,
                config=config,
            )
            if len(batched_opt) == len(batched_conformers):
                for smiles, start, end, _ in slices:
                    opt_by_smiles[smiles] = batched_opt[start:end]
            elif not batched_opt:
                for smiles, _, _, _ in slices:
                    opt_by_smiles[smiles] = []
            else:
                attributed = _attribute_partial_batch_by_symbols(batched_opt, slices)
                if attributed is not None:
                    opt_by_smiles.update(attributed)
                else:
                    for smiles in multi_atom_mols_by_smiles:
                        raw_pack = raw_by_smiles[smiles]
                        assert raw_pack is not None
                        confs, _ = raw_pack
                        opt_by_smiles[smiles] = optimize_isolated_molecules_batched(
                            confs,
                            resolved_ts_model,
                            fmax=config.fmax,
                            steps=config.reference_optimization_steps,
                            config=config,
                        )

    for smiles, mol_names in multi_atom_mols_by_smiles.items():
        opt_results = opt_by_smiles.get(smiles, [])
        finite_opt = [
            (atoms, float(e)) for atoms, e in opt_results if math.isfinite(float(e))
        ]
        if not finite_opt:
            for mol_name in mol_names:
                if config.fail_on_conformer_failure or config.fail_on_missing_reference:
                    raise OptimizationError(failed_to_optimise_conformers(mol_name))
                logger.warning("%s", failed_to_optimise_conformers(mol_name))
            continue
        best_e, best_i = min(
            ((e, i) for i, (_, e) in enumerate(finite_opt)),
            key=lambda item: item[0],
        )
        relaxed_energies = [e for _, e in finite_opt]
        for mol_name in mol_names:
            conformer_packs[mol_name] = (
                [atoms.copy() for atoms, _ in finite_opt],
                list(relaxed_energies),
            )
            molecule_energies[mol_name] = best_e
            logger.info(
                "%s isolated energy: %.4f eV (best conformer: %d)",
                mol_name,
                best_e,
                best_i,
            )

    # Model/substrate boundary: the reference stage is done, so drop the probed
    # capacity estimates too rather than carrying them into later stages.
    clear_autobatcher_cache(clear_capacity=True)
    return ReferenceEnergies(
        slab_energy=slab_energy,
        molecule_energies=molecule_energies,
        conformer_packs=conformer_packs,
    )
