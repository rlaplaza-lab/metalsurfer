#!/usr/bin/env python3
"""Competitive saturation of H2O and H on an IrO nanoparticle using metalsurfer.

Water and atomic hydrogen compete at every step until the nanoparticle surface
is saturated (best E_ads >= 0).

The IrO nanoparticle is built as a spherical cut from a hypothetical rock-salt
bulk (spacegroup 225, a = 4.0 Å). Oxides are absent from the FairChem bulk
database, so the cluster is built entirely with ASE and passed to
``prepare_substrate(slab=...)``.

Requires: metalsurfer with MLIP stack (torch-sim-atomistic, fairchem-data-oc, torch) and rdkit.
Run from project root: pip install -e . && pip install -e ".[mlip]"
On-disk output follows ``AdsorptionConfig`` (README, saturation section).

If CUDA OOM on 16GB GPUs: ensure no other GPU processes (nvidia-smi), reduce
explicit `num_placements`, or use `autobatcher_max_memory_scaler=400`.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.spacegroup import crystal

from metalsurfer import AdsorptionConfig, configure_logging, run_saturation
from metalsurfer.surface_prep import prepare_substrate

SURFACE_TYPE = "iro_nanoparticle_h2o_h_saturation"
RADIUS_ANG = 8.0  # sphere cut radius
LATTICE_A = 4.0  # rock-salt IrO lattice parameter


def build_iro_nanoparticle(radius: float = RADIUS_ANG, seed: int = 42) -> Atoms:
    """Build an IrO nanoparticle as a spherical cut from a rock-salt bulk.

    Parameters
    ----------
    radius
        Radius of the spherical cut in Å.
    seed
        Random seed for reproducibility (not currently used but kept for API
        consistency).

    Returns
    -------
    Atoms
        Non-periodic IrO cluster in a cubic vacuum box.
    """
    # Build rock-salt IrO bulk (hypothetical, spacegroup 225).
    bulk = crystal(
        ["Ir", "O"],
        basis=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        spacegroup=225,
        cellpar=(LATTICE_A, LATTICE_A, LATTICE_A, 90, 90, 90),
    )
    bulk = bulk.repeat((4, 4, 4))

    # Center at origin.
    pos = bulk.get_positions()
    center = np.mean(pos, axis=0)
    pos -= center

    # Cut sphere.
    mask = np.sum(pos**2, axis=1) <= radius**2
    np_atoms = Atoms(
        symbols=[
            s for s, m in zip(bulk.get_chemical_symbols(), mask, strict=False) if m
        ],
        positions=pos[mask],
        pbc=False,
    )

    # Place in a sufficiently large vacuum box for nanoparticle validation
    # (needs vacuum margins >= min_pbc_image_separation, default 8 Å).
    margin = 12.0
    box = 2.0 * (radius + margin)
    np_atoms.set_cell([box, box, box])
    np_atoms.center()
    return np_atoms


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

    np_atoms = build_iro_nanoparticle()
    print(f"Built IrO nanoparticle with {len(np_atoms)} atoms")

    slab = prepare_substrate(
        slab=np_atoms,
        material_type="nanoparticle",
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
                label="H2O + H competitive saturation on IrO nanoparticle",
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
