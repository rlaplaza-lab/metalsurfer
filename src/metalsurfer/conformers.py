"""Conformer generation from SMILES via RDKit and deduplication."""

import logging
import math
from typing import Any

import numpy as np
from ase import Atoms

from ._logging import warn_once
from ._numeric_defaults import (
    ENERGY_DEDUP_THRESHOLD_DEFAULT_EV,
    RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM,
)
from ._rdkit import require_rdkit_allchem, require_rdkit_chem
from .config import AdsorptionConfig
from .placement._parallel import resolve_materialize_workers

logger = logging.getLogger(__name__)

_RDKIT_SEED_MODULUS = 2**31 - 1
_MAX_SYMMETRY_DEDUP_ATOMS = 80
_MAX_SYMMETRY_AUTOMORPHISMS = 2048


def is_single_atom_pack(conformers: list[Atoms]) -> bool:
    """Return whether the pack is non-empty and the first conformer is a single atom."""
    return bool(conformers) and len(conformers[0]) == 1


def _estimate_spin_multiplicity(mol: Any) -> int:
    """Return ``2S + 1`` estimated from RDKit radical-electron counts (triplet for O2)."""
    atoms = list(mol.GetAtoms())
    total_radicals = sum(int(atom.GetNumRadicalElectrons()) for atom in atoms)
    if (
        total_radicals == 0
        and len(atoms) == 2
        and [int(a.GetAtomicNum()) for a in atoms] == [8, 8]
        and sum(int(a.GetFormalCharge()) for a in atoms) == 0
    ):
        return 3
    return 1 + total_radicals


def _rdkit_automorphism_maps(
    mol: Any,
    Chem: Any,
) -> list[list[tuple[int, int]]] | None:
    """Return atom-index automorphism maps for ``GetBestRMS``, or ``None`` if too large."""
    n_atoms = int(mol.GetNumAtoms())
    if n_atoms <= 1 or n_atoms > _MAX_SYMMETRY_DEDUP_ATOMS:
        return None

    matches = mol.GetSubstructMatches(
        mol,
        uniquify=False,
        maxMatches=_MAX_SYMMETRY_AUTOMORPHISMS + 1,
    )
    if 1 <= len(matches) <= _MAX_SYMMETRY_AUTOMORPHISMS:
        return [list(enumerate(int(idx) for idx in match)) for match in matches]

    heavy = Chem.Mol(mol)
    for atom in heavy.GetAtoms():
        atom.SetIntProp("_ms_orig_idx", int(atom.GetIdx()))
    heavy = Chem.RemoveHs(heavy)
    if int(heavy.GetNumAtoms()) < 2:
        return None
    orig_indices = [int(atom.GetIntProp("_ms_orig_idx")) for atom in heavy.GetAtoms()]
    heavy_matches = heavy.GetSubstructMatches(
        heavy,
        uniquify=False,
        maxMatches=_MAX_SYMMETRY_AUTOMORPHISMS + 1,
    )
    if 1 <= len(heavy_matches) <= _MAX_SYMMETRY_AUTOMORPHISMS:
        return [
            [
                (orig_indices[i], orig_indices[int(mapped)])
                for i, mapped in enumerate(match)
            ]
            for match in heavy_matches
        ]
    return None


def _deduplicate_rdkit_conformers(
    mol: Any,
    conf_ids: list[int],
    conformers: list[Atoms],
    energies: list[float],
    *,
    Chem: Any,
    distance_threshold: float,
    energy_threshold: float,
) -> tuple[list[Atoms], list[float]]:
    """Deduplicate conformers via RDKit symmetry-aware ``GetBestRMS`` when feasible."""
    automorphism_maps = _rdkit_automorphism_maps(mol, Chem)
    if automorphism_maps is None:
        return remove_duplicate_conformers(
            conformers,
            energies,
            distance_threshold=distance_threshold,
            energy_threshold=energy_threshold,
        )

    from rdkit.Chem import rdMolAlign

    valid: list[tuple[int, Atoms, float]] = []
    for cid, conf, raw_e in zip(conf_ids, conformers, energies, strict=True):
        e = float(raw_e)
        if not math.isfinite(e):
            continue
        pos = np.asarray(conf.get_positions(), dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
            continue
        valid.append((int(cid), conf, e))

    if len(valid) <= 1:
        return [item[1] for item in valid], [item[2] for item in valid]

    valid.sort(key=lambda item: item[2])
    prb_mol = Chem.Mol(mol)

    unique_cids: list[int] = []
    unique_conformers: list[Atoms] = []
    unique_energies: list[float] = []

    for cid, conf, energy in valid:
        is_duplicate = False
        for idx in range(len(unique_energies) - 1, -1, -1):
            ue = unique_energies[idx]
            if energy - ue >= energy_threshold:
                break
            rmsd = float(
                rdMolAlign.GetBestRMS(
                    prb_mol,
                    mol,
                    prbId=cid,
                    refId=unique_cids[idx],
                    map=automorphism_maps,
                )
            )
            if rmsd < distance_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_cids.append(cid)
            unique_conformers.append(conf)
            unique_energies.append(energy)

    logger.info(
        "Removed %d duplicate conformers (%d/%d remaining)",
        len(conformers) - len(unique_conformers),
        len(unique_conformers),
        len(conformers),
    )
    return unique_conformers, unique_energies


def create_conformers_from_smiles(
    smiles: str,
    calculator=None,
    *,
    config: AdsorptionConfig,
    ts_model=None,
) -> tuple[list[Atoms], list[float]] | None:
    """Generate 3-D conformers for *smiles* via RDKit, optionally score them.

    When *ts_model* is provided (or ``calculator._model`` for a TorchSim
    calculator), all conformers are scored in a single batched ``ts.static()``
    call instead of one-by-one through the calculator. This is significantly
    faster on GPU.

    Returns ``(conformers, energies)`` or ``None`` on failure.

    Parameters
    ----------
    smiles
        SMILES string of the molecule.
    calculator
        Optional ASE calculator for energy evaluation.
    config
        Adsorption configuration.
    ts_model
        Optional TorchSim model for batched scoring.
    """
    Chem = require_rdkit_chem("create_conformers_from_smiles")
    AllChem = require_rdkit_allchem("create_conformers_from_smiles")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("Could not parse SMILES: %s", smiles)
        return None
    if mol.GetNumAtoms() == 0:
        logger.warning("Empty SMILES contains no atoms: %s", smiles)
        return None
    if len(Chem.GetMolFrags(mol)) > 1:
        logger.warning(
            "Disconnected multi-fragment SMILES is not supported: %s", smiles
        )
        return None

    mol = Chem.AddHs(mol)
    rdkit_seed = int(config.seed) % _RDKIT_SEED_MODULUS

    conf_ids = [
        int(cid)
        for cid in AllChem.EmbedMultipleConfs(
            mol, numConfs=config.num_conformers, randomSeed=rdkit_seed
        )
    ]
    if len(conf_ids) == 0 and config.num_conformers > 1:
        conf_ids = [
            int(cid)
            for cid in AllChem.EmbedMultipleConfs(
                mol,
                numConfs=config.num_conformers,
                randomSeed=rdkit_seed,
                useRandomCoords=True,
            )
        ]
    if len(conf_ids) == 0:
        logger.warning(
            "Could not generate conformers for %s, trying single conformer", smiles
        )
        AllChem.EmbedMolecule(mol, randomSeed=rdkit_seed, useRandomCoords=True)
        if mol.GetNumConformers() == 0:
            logger.warning("Failed to generate any conformer for %s", smiles)
            return None
        conf_ids = [int(conf.GetId()) for conf in mol.GetConformers()]

    ff_threads = resolve_materialize_workers(config.n_jobs, n_tasks=len(conf_ids))
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is not None:
        ff_results = list(AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=ff_threads))
        for conf_id, (status, _ff_energy) in zip(conf_ids, ff_results, strict=False):
            if status == 1:
                logger.debug(
                    "MMFF did not converge for conformer %d of %s", conf_id, smiles
                )
    else:
        warn_once(
            logger,
            f"mmff_unsupported:{smiles}",
            "MMFF parameters unavailable for %s; falling back to UFF conformer optimization",
            smiles,
        )
        try:
            ff_results = list(
                AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=ff_threads)
            )
        except Exception:
            logger.debug(
                "UFF conformer optimization failed for %s", smiles, exc_info=True
            )
            ff_results = [(-1, float("nan"))] * len(conf_ids)

    finite_coords: list[tuple[int, np.ndarray]] = []
    valid_ff_coords: list[tuple[int, np.ndarray]] = []
    for idx, conf_id in enumerate(conf_ids):
        conf = mol.GetConformer(conf_id)
        positions = np.asarray(conf.GetPositions(), dtype=float)
        if not np.all(np.isfinite(positions)):
            continue
        finite_coords.append((conf_id, positions))
        if idx < len(ff_results):
            status, ff_energy = ff_results[idx]
            if int(status) != -1 and math.isfinite(float(ff_energy)):
                valid_ff_coords.append((conf_id, positions))

    selected_coords = valid_ff_coords if valid_ff_coords else finite_coords
    if not selected_coords:
        logger.warning("No conformers with finite coordinates for %s", smiles)
        return None

    charge = int(Chem.GetFormalCharge(mol))
    spin = _estimate_spin_multiplicity(mol)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    kept_conf_ids: list[int] = []
    conformers: list[Atoms] = []
    for conf_id, positions in selected_coords:
        atoms = Atoms(symbols=symbols, positions=positions)
        atoms.cell = [config.vacuum_box_size] * 3
        atoms.set_pbc([False, False, False])
        atoms.info["charge"] = charge
        atoms.info["spin"] = spin
        kept_conf_ids.append(conf_id)
        conformers.append(atoms)

    score_model = ts_model
    if score_model is None and calculator is not None:
        score_model = getattr(calculator, "_model", None)

    # Lone atoms have no GNN edges; reference.py uses UMA atom_refs for E_mol.
    score_single_atom = is_single_atom_pack(conformers)
    if score_model is not None and conformers and not score_single_atom:
        # Lazy: importing metalsurfer.optimization pulls torch via _deps.
        from .optimization import batch_static

        results = batch_static(conformers, score_model, require_finite_energy=False)
        energies = [e for e, _f in results]
    elif calculator is not None and not score_single_atom:
        energies = []
        for atoms in conformers:
            atoms.calc = calculator
            energies.append(atoms.get_potential_energy())
    else:
        energies = [0.0] * len(conformers)

    conformers, energies = _deduplicate_rdkit_conformers(
        mol,
        kept_conf_ids,
        conformers,
        energies,
        Chem=Chem,
        distance_threshold=config.rmsd_dedup_threshold,
        energy_threshold=config.energy_dedup_threshold,
    )
    if not conformers:
        logger.warning("All conformers for %s had non-finite energies", smiles)
        return None
    logger.info("Created %d conformers for %s", len(conformers), smiles)
    if (calculator is not None or ts_model is not None) and energies:
        logger.info("Energies range: %.4f to %.4f eV", min(energies), max(energies))
    return conformers, energies


def remove_duplicate_conformers(
    conformers: list[Atoms],
    energies: list[float],
    distance_threshold: float = RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM,
    energy_threshold: float = ENERGY_DEDUP_THRESHOLD_DEFAULT_EV,
) -> tuple[list[Atoms], list[float]]:
    """Remove near-duplicate conformers by centred RMSD + energy.

    Parameters
    ----------
    conformers
        List of ASE Atoms objects.
    energies
        Energy value for each conformer.
    distance_threshold
        RMSD threshold for duplicates.
    energy_threshold
        Energy difference threshold for duplicates.
    """
    if len(conformers) != len(energies):
        raise ValueError(
            f"conformers and energies must have the same length, "
            f"got {len(conformers)} and {len(energies)}"
        )
    if not conformers:
        return [], []

    valid_records: list[tuple[Atoms, float, np.ndarray, tuple[str, ...]]] = []
    for conf, raw_e in zip(conformers, energies, strict=True):
        e = float(raw_e)
        if not math.isfinite(e):
            continue
        pos = np.asarray(conf.get_positions(), dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
            continue
        centered_pos = pos - pos.mean(axis=0) if len(pos) > 0 else pos
        valid_records.append(
            (conf, e, centered_pos, tuple(conf.get_chemical_symbols()))
        )

    if len(valid_records) <= 1:
        return [rec[0] for rec in valid_records], [rec[1] for rec in valid_records]

    valid_records.sort(key=lambda rec: rec[1])

    unique_conformers: list[Atoms] = []
    unique_energies: list[float] = []
    unique_centered: list[np.ndarray] = []
    unique_symbols: list[tuple[str, ...]] = []

    for conformer, energy, centered_pos, syms in valid_records:
        is_duplicate = False
        for idx in range(len(unique_energies) - 1, -1, -1):
            ue = unique_energies[idx]
            if energy - ue >= energy_threshold:
                break
            if syms != unique_symbols[idx]:
                continue
            rmsd = _kabsch_rmsd(centered_pos, unique_centered[idx], centered=True)
            if rmsd < distance_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_conformers.append(conformer)
            unique_energies.append(energy)
            unique_centered.append(centered_pos)
            unique_symbols.append(syms)

    logger.info(
        "Removed %d duplicate conformers (%d/%d remaining)",
        len(conformers) - len(unique_conformers),
        len(unique_conformers),
        len(conformers),
    )
    return unique_conformers, unique_energies


def _kabsch_rmsd(
    pos_a: np.ndarray, pos_b: np.ndarray, *, centered: bool = False
) -> float:
    """RMSD after optimal Kabsch rotation, so orientation-equivalent conformers match.

    Both point sets are centred on their centroids (unless *centered* is True),
    then ``pos_a`` is rotated by the optimal rotation (SVD of the
    cross-covariance) before measuring RMSD against ``pos_b``. Returns ``inf``
    when the atom counts disagree.
    """
    a = np.asarray(pos_a, dtype=float)
    b = np.asarray(pos_b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        return float("inf")
    if len(a) == 0:
        return 0.0
    if not centered:
        a = a - np.mean(a, axis=0)
        b = b - np.mean(b, axis=0)
    if len(a) == 1:
        return float(np.linalg.norm(a[0] - b[0]))
    H = a.T @ b
    U, _S, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(Vt.T @ U.T)) >= 0.0 else -1.0
    rot = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    a_rot = a @ rot.T
    return float(np.sqrt(np.mean(np.sum((a_rot - b) ** 2, axis=1))))
