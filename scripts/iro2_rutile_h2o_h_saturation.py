#!/usr/bin/env python3
"""Competitive saturation of H2O and H on a rutile IrO2(110) slab using metalsurfer.

Water and atomic hydrogen compete at every step until the slab surface is
saturated (best E_ads >= 0).

The rutile IrO2(110) substrate is built with ASE (``ase.spacegroup`` +
``ase.build.surface``) because oxides are absent from the FairChem bulk
database. A (3, 3, 1) supercell of the 4-layer (110) slab ensures at least
100 substrate atoms.

Requires: metalsurfer with MLIP stack (torch-sim-atomistic, fairchem-data-oc, torch) and rdkit.
Run from project root: pip install -e . && pip install -e ".[mlip]"
On-disk output follows ``AdsorptionConfig`` (README, saturation section).

If CUDA OOM on 16GB GPUs: ensure no other GPU processes (nvidia-smi), reduce
explicit `num_placements`, or use `autobatcher_max_memory_scaler=400`.
"""

from __future__ import annotations

from ase.build import surface
from ase.spacegroup import crystal

from metalsurfer import AdsorptionConfig, configure_logging, run_saturation
from metalsurfer.surface_prep import prepare_substrate

SURFACE_TYPE = "iro2_rutile_h2o_h_saturation"
RUTILE_A = 4.498  # Å, IrO2 rutile lattice parameter
RUTILE_C = 3.154  # Å
RUTILE_U = 0.307  # internal coordinate for O in rutile


def build_iro2_rutile_110():
    """Build a rutile IrO2(110) slab with ASE.

    Returns a (3, 3, 1) supercell of the 4-layer (110) surface, which yields
    well over 100 atoms.
    """
    bulk = crystal(
        ["Ir", "O"],
        basis=[(0.0, 0.0, 0.0), (RUTILE_U, RUTILE_U, 0.0)],
        spacegroup=136,
        cellpar=(RUTILE_A, RUTILE_A, RUTILE_C, 90, 90, 90),
    )
    slab = surface(bulk, (1, 1, 0), layers=4, vacuum=15.0)
    return slab.repeat((3, 3, 1))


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

    slab_atoms = build_iro2_rutile_110()
    print(f"Built rutile IrO2(110) substrate with {len(slab_atoms)} atoms")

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
                label="H2O + H competitive saturation on IrO2(110)",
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
