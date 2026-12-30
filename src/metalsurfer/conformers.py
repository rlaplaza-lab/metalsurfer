"""Conformer generation from SMILES via RDKit and deduplication."""

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

from . import _rdkit
from ._logging import warn_once
from ._numeric_defaults import (
    ENERGY_DEDUP_THRESHOLD_DEFAULT_EV,
    INT32_SEED_MODULUS,
    RMSD_DEDUP_THRESHOLD_DEFAULT_ANGSTROM,
)
from ._rdkit import (
    parse_smiles_preserving_mapped_hs,
    require_rdkit_chem,
)
from ._utils import deduplicate_sorted_by_energy_window
from .config import AdsorptionConfig
from .exceptions import DependencyMissingError
from .placement._parallel import resolve_materialize_workers

logger = logging.getLogger(__name__)

# Combinatorial caps on graph-automorphism enumeration (GetSubstructMatches /
# GetBestRMS) to keep symmetry-aware conformer dedup bounded on large symmetric
# oligomers (e.g. long alkyl chains or polyaromatics).
_MAX_SYMMETRY_DEDUP_ATOMS = 80
_MAX_SYMMETRY_AUTOMORPHISMS = 2048


def is_single_atom_pack(conformers: list[Atoms]) -> bool:
    """Return whether the pack is non-empty and the first conformer is a single atom."""
    return bool(conformers) and len(conformers[0]) == 1


# Ground-state Hund's-rule spin multiplicity (2S + 1) for isolated neutral atoms.
_NEUTRAL_ATOM_SPIN_MULTIPLICITY: dict[int, int] = {
    1: 2,
    2: 1,  # H, He
    3: 2,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 3,
    9: 2,
    10: 1,  # Li..Ne
    11: 2,
    12: 1,
    13: 2,
    14: 3,
    15: 4,
    16: 3,
    17: 2,
    18: 1,  # Na..Ar
    19: 2,
    20: 1,  # K, Ca
    21: 2,
    22: 3,
    23: 4,
    24: 7,
    25: 6,
    26: 5,
    27: 4,
    28: 3,
    29: 2,
    30: 1,  # Sc..Zn
    31: 2,
    32: 3,
    33: 4,
    34: 3,
    35: 2,
    36: 1,  # Ga..Kr
    37: 2,
    38: 1,  # Rb, Sr
    39: 2,
    40: 3,
    41: 6,
    42: 7,
    43: 6,
    44: 5,
    45: 4,
    46: 1,
    47: 2,
    48: 1,  # Y..Cd
    49: 2,
    50: 3,
    51: 4,
    52: 3,
    53: 2,
    54: 1,  # In..Xe
    55: 2,
    56: 1,  # Cs, Ba
    57: 2,  # La (5d1 6s2)
    58: 3,  # Ce (4f1 5d1 6s2; Hund's-rule / scalar-relativistic triplet)
    59: 4,  # Pr (4f3 6s2)
    60: 5,  # Nd (4f4 6s2)
    61: 6,  # Pm (4f5 6s2)
    62: 7,  # Sm (4f6 6s2)
    63: 8,  # Eu (4f7 6s2)
    64: 9,  # Gd (4f7 5d1 6s2)
    65: 6,  # Tb (4f9 6s2)
    66: 5,  # Dy (4f10 6s2)
    67: 4,  # Ho (4f11 6s2)
    68: 3,  # Er (4f12 6s2)
    69: 2,  # Tm (4f13 6s2)
    70: 1,  # Yb (4f14 6s2)
    71: 2,  # Lu (4f14 5d1 6s2)
    72: 3,
    73: 4,
    74: 5,
    75: 6,
    76: 5,
    77: 4,
    78: 3,
    79: 2,
    80: 1,  # Hf..Hg
    81: 2,
    82: 3,
    83: 4,
    84: 3,
    85: 2,
    86: 1,  # Tl..Rn
    87: 2,
    88: 1,  # Fr, Ra (7s1, 7s2)
}

_TRIPLET_HOMONUCLEAR_DIATOMICS: frozenset[int] = frozenset(
    {atomic_numbers["O"], atomic_numbers["S"]}
)
_OPEN_SHELL_BLOCK_Z: frozenset[int] = frozenset(
    (
        *range(21, 31),  # 3d: Sc..Zn
        *range(39, 49),  # 4d: Y..Cd
        *range(57, 72),  # 4f: La..Lu
        *range(72, 81),  # 5d: Hf..Hg
        *range(89, 104),  # 5f: Ac..Lr
    )
)


def _estimate_spin_multiplicity(mol: Any) -> int:
    """Return ``2S + 1`` from ground-state atomic Hund's rules or RDKit radical counts."""
    atoms = list(mol.GetAtoms())
    total_charge = sum(int(a.GetFormalCharge()) for a in atoms)
    if len(atoms) == 1 and total_charge == 0:
        z = int(atoms[0].GetAtomicNum())
        if z in _NEUTRAL_ATOM_SPIN_MULTIPLICITY:
            return _NEUTRAL_ATOM_SPIN_MULTIPLICITY[z]
    total_radicals = sum(int(atom.GetNumRadicalElectrons()) for atom in atoms)
    open_shell_syms = sorted(
        {
            atom.GetSymbol()
            for atom in atoms
            if int(atom.GetAtomicNum()) in _OPEN_SHELL_BLOCK_Z
        }
    )
    if open_shell_syms:
        fallback_spin = 1 + total_radicals
        formula = "".join(sorted(a.GetSymbol() for a in atoms))
        warn_once(
            logger,
            f"open_shell_spin:{formula}:{total_charge}:{fallback_spin}",
            "Species containing d/f-block element(s) %s (charge=%+d) cannot "
            "have its high-spin multiplicity inferred from SMILES alone; "
            "falling back to RDKit radical count (spin=%d). Set "
            "atoms.info['spin'] explicitly if needed.",
            ", ".join(open_shell_syms),
            total_charge,
            fallback_spin,
        )
        return fallback_spin
    if (
        total_radicals == 0
        and len(atoms) == 2
        and total_charge == 0
        and int(atoms[0].GetAtomicNum()) == int(atoms[1].GetAtomicNum())
        and int(atoms[0].GetAtomicNum()) in _TRIPLET_HOMONUCLEAR_DIATOMICS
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

    # Strip only carbon-bonded hydrogens so polar/heteroatom H torsions
    # (-OH, -NH, -SH) remain distinct when falling back from full symmetry.
    reduced = Chem.RWMol(mol)
    for atom in reduced.GetAtoms():
        atom.SetIntProp("_ms_orig_idx", int(atom.GetIdx()))
    ch_indices = sorted(
        (
            int(atom.GetIdx())
            for atom in reduced.GetAtoms()
            if int(atom.GetAtomicNum()) == 1
            and len(atom.GetNeighbors()) == 1
            and int(atom.GetNeighbors()[0].GetAtomicNum()) == 6
        ),
        reverse=True,
    )
    for idx in ch_indices:
        reduced.RemoveAtom(idx)
    reduced_mol = reduced.GetMol()
    if int(reduced_mol.GetNumAtoms()) < 2:
        return None
    orig_indices = [
        int(atom.GetIntProp("_ms_orig_idx")) for atom in reduced_mol.GetAtoms()
    ]
    reduced_matches = reduced_mol.GetSubstructMatches(
        reduced_mol,
        uniquify=False,
        maxMatches=_MAX_SYMMETRY_AUTOMORPHISMS + 1,
    )
    if 1 <= len(reduced_matches) <= _MAX_SYMMETRY_AUTOMORPHISMS:
        return [
            [
                (orig_indices[i], orig_indices[int(mapped)])
                for i, mapped in enumerate(match)
            ]
            for match in reduced_matches
        ]
    return None


def _deduplicate_conformer_records[T](
    conformers: Sequence[Atoms],
    energies: Sequence[float],
    *,
    distance_threshold: float,
    energy_threshold: float,
    key_fn: Callable[[int, Atoms, np.ndarray], T],
    is_duplicate_fn: Callable[[T, T], bool],
) -> tuple[list[Atoms], list[float]]:
    """Filter finite conformers, sort by energy, deduplicate in energy window, and log."""
    do_dedup = distance_threshold > 0.0 and energy_threshold > 0.0
    valid: list[tuple[Atoms, float, T | None]] = []
    for idx, (conf, raw_e) in enumerate(zip(conformers, energies, strict=True)):
        e = float(raw_e)
        if not math.isfinite(e):
            continue
        pos = np.asarray(conf.get_positions(), dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
            continue
        valid.append((conf, e, key_fn(idx, conf, pos) if do_dedup else None))
    valid.sort(key=lambda rec: rec[1])
    if len(valid) <= 1 or not do_dedup:
        return [rec[0] for rec in valid], [rec[1] for rec in valid]
    unique_records, _ = deduplicate_sorted_by_energy_window(
        valid,
        energy_fn=lambda rec: rec[1],
        energy_threshold=energy_threshold,
        is_duplicate_fn=lambda cand, kept: is_duplicate_fn(cand[2], kept[2]),  # type: ignore[arg-type]
    )
    unique_conformers = [rec[0] for rec in unique_records]
    unique_energies = [rec[1] for rec in unique_records]
    logger.info(
        "Removed %d duplicate conformers (%d/%d remaining)",
        len(valid) - len(unique_conformers),
        len(unique_conformers),
        len(valid),
    )
    return unique_conformers, unique_energies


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
    automorphism_maps = (
        None
        if distance_threshold <= 0.0 or energy_threshold <= 0.0
        else _rdkit_automorphism_maps(mol, Chem)
    )
    if automorphism_maps is None:
        return remove_duplicate_conformers(
            conformers,
            energies,
            distance_threshold=distance_threshold,
            energy_threshold=energy_threshold,
        )

    from rdkit.Chem import rdMolAlign

    prb_mol = Chem.Mol(mol)
    return _deduplicate_conformer_records(
        conformers,
        energies,
        distance_threshold=distance_threshold,
        energy_threshold=energy_threshold,
        key_fn=lambda idx, _conf, _pos: int(conf_ids[idx]),
        is_duplicate_fn=lambda cand_id, kept_id: (
            float(
                rdMolAlign.GetBestRMS(
                    prb_mol,
                    mol,
                    prbId=cand_id,
                    refId=kept_id,
                    map=automorphism_maps,
                )
            )
            < distance_threshold
        ),
    )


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
    AllChem = _rdkit.AllChem
    if AllChem is None:
        raise DependencyMissingError(
            "rdkit", "create_conformers_from_smiles", _rdkit._RDKIT_INSTALL_HINT
        )

    mol = parse_smiles_preserving_mapped_hs(
        smiles, feature="create_conformers_from_smiles"
    )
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
    mol_meta: tuple[list[str], int, int] | None = None

    def _build_boxed_atoms(positions: np.ndarray) -> Atoms:
        nonlocal mol_meta
        if mol_meta is None:
            mol_meta = (
                [atom.GetSymbol() for atom in mol.GetAtoms()],
                int(Chem.GetFormalCharge(mol)),
                _estimate_spin_multiplicity(mol),
            )
        symbols, charge, spin = mol_meta
        atoms = Atoms(symbols=symbols, positions=positions)
        atoms.cell = [config.vacuum_box_size] * 3
        atoms.set_pbc([False, False, False])
        atoms.info["charge"] = charge
        atoms.info["spin"] = spin
        return atoms

    if mol.GetNumAtoms() == 1:
        # Lone atoms have a single trivial conformer and no GNN edges;
        # reference.py uses UMA atom_refs for E_mol.
        logger.info("Created 1 conformer for %s", smiles)
        return [_build_boxed_atoms(np.zeros((1, 3), dtype=float))], [0.0]

    rdkit_seed = int(config.seed) % INT32_SEED_MODULUS

    conf_ids: list[int] = []
    for use_random in (False, True):
        embed_kwargs: dict[str, Any] = {
            "numConfs": config.num_conformers,
            "randomSeed": rdkit_seed,
        }
        if use_random:
            embed_kwargs["useRandomCoords"] = True
        conf_ids = [int(cid) for cid in AllChem.EmbedMultipleConfs(mol, **embed_kwargs)]
        if conf_ids:
            break
    if len(conf_ids) == 0:
        logger.warning("Failed to generate any conformer for %s", smiles)
        return None

    ff_threads = resolve_materialize_workers(config.n_jobs, n_tasks=len(conf_ids))
    use_mmff = AllChem.MMFFGetMoleculeProperties(mol) is not None
    ff_name = "MMFF" if use_mmff else "UFF"
    if not use_mmff:
        warn_once(
            logger,
            f"mmff_unsupported:{smiles}",
            "MMFF parameters unavailable for %s; falling back to UFF conformer optimization",
            smiles,
        )
    ff_fn = (
        AllChem.MMFFOptimizeMoleculeConfs
        if use_mmff
        else AllChem.UFFOptimizeMoleculeConfs
    )
    try:
        ff_results = list(ff_fn(mol, numThreads=ff_threads))
    except (RuntimeError, ValueError):
        logger.debug(
            "%s conformer optimization failed for %s", ff_name, smiles, exc_info=True
        )
        ff_results = [(-1, float("nan"))] * len(conf_ids)
    if len(ff_results) != len(conf_ids):
        logger.warning(
            "%s conformer optimization returned %d result(s) for %d conformer(s) of %s; "
            "ignoring force-field energies",
            ff_name,
            len(ff_results),
            len(conf_ids),
            smiles,
        )
        ff_results = [(-1, float("nan"))] * len(conf_ids)
    for conf_id, (status, _ff_energy) in zip(conf_ids, ff_results, strict=True):
        if status == 1:
            logger.debug(
                "%s did not converge for conformer %d of %s", ff_name, conf_id, smiles
            )

    finite_coords: list[tuple[int, np.ndarray]] = []
    valid_ff_coords: list[tuple[int, np.ndarray]] = []
    for conf_id, (status, ff_energy) in zip(conf_ids, ff_results, strict=True):
        conf = mol.GetConformer(conf_id)
        positions = np.asarray(conf.GetPositions(), dtype=float)
        if not np.all(np.isfinite(positions)):
            continue
        finite_coords.append((conf_id, positions))
        if int(status) != -1 and math.isfinite(float(ff_energy)):
            valid_ff_coords.append((conf_id, positions))

    selected_coords = valid_ff_coords if valid_ff_coords else finite_coords
    if not selected_coords:
        logger.warning("No conformers with finite coordinates for %s", smiles)
        return None

    kept_conf_ids = [conf_id for conf_id, _ in selected_coords]
    conformers = [_build_boxed_atoms(positions) for _, positions in selected_coords]

    score_model = ts_model
    if score_model is None and calculator is not None:
        score_model = getattr(calculator, "_model", None)

    if score_model is not None:
        # Lazy: importing metalsurfer.optimization pulls torch via _deps.
        from .optimization import batch_static

        results = batch_static(
            conformers, score_model, config=config, require_finite_energy=False
        )
        energies = [e for e, _f in results]
    elif calculator is not None:
        energies = []
        for atoms in conformers:
            atoms.calc = calculator
            try:
                energies.append(atoms.get_potential_energy())
            finally:
                atoms.calc = None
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
    if calculator is not None or ts_model is not None:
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

    return _deduplicate_conformer_records(
        conformers,
        energies,
        distance_threshold=distance_threshold,
        energy_threshold=energy_threshold,
        key_fn=lambda _idx, conf, pos: (
            pos - pos.mean(axis=0) if len(pos) > 0 else pos,
            tuple(conf.get_chemical_symbols()),
        ),
        is_duplicate_fn=lambda cand, kept: (
            cand[1] == kept[1]
            and _kabsch_rmsd(cand[0], kept[0], centered=True) < distance_threshold
        ),
    )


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
