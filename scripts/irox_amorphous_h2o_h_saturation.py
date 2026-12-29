#!/usr/bin/env python3
"""Competitive saturation of H2O and H on an amorphous IrO_x slab using metalsurfer.

Water and atomic hydrogen compete at every step until the amorphous oxide
surface is saturated (best E_ads >= 0).

The amorphous IrO_x substrate (x = 2.3) is built by random deposition of Ir
and O atoms into a periodic box with minimum-distance constraints, followed by
a short MLIP relaxation via ``prepare_substrate``. This yields a disordered
oxide slab without requiring a melt-quench MD simulation.

Requires: metalsurfer with MLIP stack (torch-sim-atomistic, fairchem-data-oc, torch) and rdkit.
Run from project root: pip install -e . && pip install -e ".[mlip]"
On-disk output follows ``AdsorptionConfig`` (see ``docs/guides/architecture.rst`` and ``docs/guides/configuration.rst``).

If CUDA OOM on 16GB GPUs: ensure no other GPU processes (nvidia-smi), reduce
explicit `num_placements`, or use `autobatcher_max_memory_scaler=400`.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from metalsurfer import AdsorptionConfig, configure_logging, run_saturation
from metalsurfer.surface_prep import prepare_substrate

SURFACE_TYPE = "irox_amorphous_h2o_h_saturation"
# Stoichiometry: IrO_2.3 -> 33 Ir + 76 O = 109 atoms (≥100)
N_IR = 33
N_O = 76
CELL = np.array([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 25.0]])
SLAB_HEIGHT = 12.0  # atoms placed in z ∈ [0, SLAB_HEIGHT]
SEED = 42


def _min_distance(sym1: str, sym2: str, scale: float = 1.0) -> float:
    """Return a minimum pair distance based on ASE covalent radii."""
    r1 = covalent_radii[atomic_numbers[sym1]]
    r2 = covalent_radii[atomic_numbers[sym2]]
    return (r1 + r2) * scale


def build_amorphous_irox_slab(
    n_ir: int = N_IR,
    n_o: int = N_O,
    cell: np.ndarray = CELL,
    slab_height: float = SLAB_HEIGHT,
    seed: int = SEED,
    max_attempts_per_atom: int = 10000,
) -> Atoms:
    """Build an amorphous IrO_x slab by random deposition with rejection sampling.

    Parameters
    ----------
    n_ir
        Number of Ir atoms.
    n_o
        Number of O atoms.
    cell
        3x3 cell matrix. Atoms are placed in the bottom ``slab_height`` region.
    slab_height
        Height along z (Å) in which atoms are deposited; the remainder is vacuum.
    seed
        RNG seed for reproducible placement.
    max_attempts_per_atom
        Maximum rejection-sampling attempts before giving up on a single atom.

    Returns
    -------
    Atoms
        Periodic slab with PBC ``[True, True, False]``.
    """
    rng = np.random.default_rng(seed)

    # Prepare species list and shuffle for interspersed placement.
    species = ["Ir"] * n_ir + ["O"] * n_o
    rng.shuffle(species)

    positions: list[np.ndarray] = []
    syms: list[str] = []

    # Pre-compute minimum distance matrix.
    unique_species = ("Ir", "O")
    min_dist = {
        (s1, s2): _min_distance(s1, s2, scale=1.0)
        for s1 in unique_species
        for s2 in unique_species
    }

    cell_arr = np.asarray(cell, dtype=float)
    a_vec, b_vec = cell_arr[0], cell_arr[1]
    inv_cell = np.linalg.inv(cell_arr)
    for sym in species:
        placed = False
        for _ in range(max_attempts_per_atom):
            # Random fractional in-plane position + height in the slab region.
            u, v = rng.random(2)
            pos = u * a_vec + v * b_vec
            pos[2] = rng.random() * slab_height

            # Check xy-periodic minimum-image distances against placed atoms.
            too_close = False
            for other_pos, other_sym in zip(positions, syms, strict=False):
                d_min = min_dist[(sym, other_sym)]
                delta = pos - other_pos
                frac = delta @ inv_cell
                frac[:2] -= np.round(frac[:2])
                delta = frac @ cell_arr
                if np.linalg.norm(delta) < d_min:
                    too_close = True
                    break

            if not too_close:
                positions.append(pos)
                syms.append(sym)
                placed = True
                break

        if not placed:
            raise RuntimeError(
                f"Failed to place atom {sym} after {max_attempts_per_atom} "
                "attempts. The slab region may be too small or the density too high."
            )

    return Atoms(
        symbols=syms, positions=positions, cell=cell_arr, pbc=[True, True, False]
    )


def main():
    configure_logging(default_level="INFO")
    surface_type = SURFACE_TYPE
    results_dir = f"results_{surface_type}"

    config = AdsorptionConfig(
        model_name="uma-s-1p2",
        task_name="oc25",
        seed=42,
        num_conformers=2,
        num_placements=250,
        autobatcher_max_memory_padding=0.8,
        autobatcher_max_memory_scaler=500,
        autobatcher_max_atoms_to_try=5000,
        device="cuda",
        multi_molecule_saturation=True,
        skip_topology_check=False,
        skip_desorption_check=False,
        relaxation_steps=500,
    )

    slab_atoms = build_amorphous_irox_slab()
    print(f"Built amorphous IrO_x substrate with {len(slab_atoms)} atoms")

    slab = prepare_substrate(
        slab=slab_atoms,
        material_type="slab",
        config=config,
        results_dir=results_dir,
    )

    campaign = run_saturation(
        substrate=slab,
        molecules=[("O", "water"), ("[H]", "hydrogen")],
        config=config,
        surface_type=surface_type,
        skip_existing=False,
    )

    print()
    if campaign.runs:
        print(
            campaign.format_completion(
                label="H2O + H competitive saturation on amorphous IrO_x",
                results_dir=results_dir,
            )
        )
    else:
        print("No saturation results (no valid placements found).")
        if campaign.failure_summary:
            print()
            print(campaign.format_failure_summary())


if __name__ == "__main__":
    main()
