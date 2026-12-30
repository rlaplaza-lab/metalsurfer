"""Shared test data factories for ML / Bayesian and saturation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from metalsurfer.ml.features import FEATURE_NAMES
from metalsurfer.models import (
    BOTransferInfo,
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    SaturationRunResult,
    SaturationStepResult,
    ScreeningResult,
)

from .conftest import make_screening_result, make_slab

# Top-layer z for default ``make_slab()`` (n_layers=3, spacing=2.7 → max z = 5.4).
DEFAULT_TEST_SLAB_SURFACE_Z = 5.4


def make_random_dataset_df(n: int, *, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic campaign-style DataFrame with *n* valid placement rows."""
    rng = np.random.RandomState(seed)
    mols = ["ethanol", "methanol", "water", "CO"]
    smiles_map = {"ethanol": "CCO", "methanol": "CO", "water": "O", "CO": "[C-]#[O+]"}
    rows = []
    for i in range(n):
        mol = mols[i % len(mols)]
        z_off = float(rng.uniform(2, 3))
        tilt = float(rng.choice([0, 15, 30, 45, 60, 90]))
        e_ads = -0.5 * z_off + 0.01 * tilt + float(rng.normal(0, 0.1))
        surf_z = DEFAULT_TEST_SLAB_SURFACE_Z
        rows.append(
            {
                "molecule": mol,
                "smiles": smiles_map[mol],
                "surface_id": "Cu_fcc111",
                "placement_id": i,
                "conformer_index": i % 3,
                "x_abs": float(rng.uniform(-4, 4)),
                "y_abs": float(rng.uniform(-4, 4)),
                "surface_ref_z_abs": surf_z,
                "z_abs": surf_z + z_off,
                "quat_w": 1.0,
                "quat_x": 0.0,
                "quat_y": 0.0,
                "quat_z": 0.0,
                "energy_adsorption": e_ads,
                "energy_adslab": float(-150 + e_ads),
                "energy_slab": -145.0,
                "energy_adsorbate": -5.0,
                "distance": 2.3,
            }
        )
    return pd.DataFrame(rows)


def make_random_xy(n: int, *, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Build synthetic ``(X, y)`` matching ``FEATURE_NAMES`` for surrogate/BO tests."""
    df = make_random_dataset_df(n, seed=seed)
    X = pd.DataFrame(
        {
            "x": df["x_abs"],
            "y": df["y_abs"],
            "z": df["z_abs"],
            "conformer_index": df["conformer_index"].astype(float),
            "quat_w": df["quat_w"],
            "quat_x": df["quat_x"],
            "quat_y": df["quat_y"],
            "quat_z": df["quat_z"],
        },
        columns=FEATURE_NAMES,
    )
    return X, df["energy_adsorption"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Saturation scaffolding
# ---------------------------------------------------------------------------


def make_saturation_step(
    *,
    step: int = 1,
    molecule: str = "water",
    n_molecules_on_slab: int = 0,
    best_result: ScreeningResult | None = None,
    all_results: list[ScreeningResult] | None = None,
    bo_transfer_enabled: bool = False,
    transfer: BOTransferInfo | None = None,
    energy_adsorption: float = -1.0,
    **screening_kwargs,
) -> SaturationStepResult:
    """Build a SaturationStepResult; creates a screening best_result if omitted."""
    if best_result is None:
        best_result = make_screening_result(
            molecule=molecule,
            placement_id=0,
            energy_adsorption=energy_adsorption,
            distance=2.5,
            **screening_kwargs,
        )
    if all_results is None:
        all_results = [best_result]
    if transfer is None:
        transfer = BOTransferInfo()
    return SaturationStepResult(
        step=step,
        molecule=molecule,
        n_molecules_on_slab=n_molecules_on_slab,
        best_result=best_result,
        all_results=all_results,
        bo_transfer_enabled=bo_transfer_enabled,
        transfer=transfer,
    )


def make_saturation_run(
    *,
    molecule: str = "water",
    steps: list[SaturationStepResult] | None = None,
    n_molecules_at_saturation: int | None = None,
    final_slab_atoms=None,
    **step_kwargs,
) -> SaturationRunResult:
    """Build a SaturationRunResult with one step by default."""
    if steps is None:
        steps = [make_saturation_step(molecule=molecule, **step_kwargs)]
    if n_molecules_at_saturation is None:
        n_molecules_at_saturation = len(steps)
    if final_slab_atoms is None:
        final_slab_atoms = make_slab()
    return SaturationRunResult(
        molecule=molecule,
        steps=list(steps),
        n_molecules_at_saturation=n_molecules_at_saturation,
        final_slab_atoms=final_slab_atoms,
    )


def make_multi_mol_saturation_run(
    *,
    molecules: list[str] | None = None,
    steps: list[MultiMolSaturationStepResult] | None = None,
    n_molecules_at_saturation: int | None = None,
    final_slab_atoms=None,
    molecule_counts: dict[str, int] | None = None,
    winning_molecule: str | None = None,
    energy_adsorption: float = -1.0,
) -> MultiMolSaturationRunResult:
    """Build a MultiMolSaturationRunResult with one step by default."""
    molecules = list(molecules) if molecules is not None else ["water"]
    winner = winning_molecule or molecules[0]
    if steps is None:
        best = make_screening_result(
            molecule=winner,
            placement_id=0,
            energy_adsorption=energy_adsorption,
            distance=2.5,
        )
        steps = [
            MultiMolSaturationStepResult(
                step=1,
                winning_molecule=winner,
                n_molecules_on_slab=0,
                best_result=best,
                per_molecule_results={
                    name: [best] if name == winner else [] for name in molecules
                },
                per_molecule_budgets={name: 100 for name in molecules},
                bo_transfer_enabled=False,
            )
        ]
    if n_molecules_at_saturation is None:
        n_molecules_at_saturation = len(steps)
    if final_slab_atoms is None:
        final_slab_atoms = make_slab()
    if molecule_counts is None:
        molecule_counts = {name: 0 for name in molecules}
        molecule_counts[winner] = n_molecules_at_saturation
    return MultiMolSaturationRunResult(
        molecules=molecules,
        steps=list(steps),
        n_molecules_at_saturation=n_molecules_at_saturation,
        final_slab_atoms=final_slab_atoms,
        molecule_counts=molecule_counts,
    )
