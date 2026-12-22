#!/usr/bin/env python3
"""Formaldehyde placements on the DFT tri-n-butylstannyl / Pt(111) geometry.

The substrate is ``structures/POSCAR_Sn`` (VASP, selective dynamics): an
8x8x4 Pt(111) slab with one DFT-optimized tri-n-butylstannyl. This script does
not rebuild the slab and does not relax the platinum or the stannyl. It only
places formaldehyde and relaxes those placements.

Site enumeration uses the 256 Pt atoms. The stannyl is an existing adsorbate, so
sites that sit on it are dropped and formaldehyde poses that bond to it are
rejected. Every substrate atom, including the stannyl, is held fixed.

Metalsurfer shifts the slab so the lowest atom is at z = 0 before the
calculator sees it. Bond lengths and the in-plane cell are the DFT geometry.
Printed energies are MLIP adsorption energies of formaldehyde on that fixed slab.

Run from the repository root:

    python scripts/tributylstannyl_formaldehyde_pt111_8x8.py
    python scripts/tributylstannyl_formaldehyde_pt111_8x8.py --summarize

``num_placements`` is left unset so metalsurfer sizes the batch to the GPU.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read

from metalsurfer import (
    AdsorptionConfig,
    configure_logging,
    prepare_substrate,
    run_adsorption,
)
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.surface_prep import Substrate, compute_minimum_supercell

PREFIX = "tributylstannyl_formaldehyde_pt111_8x8"
POSCAR_PATH = Path("structures/POSCAR_Sn")
N_PT = 256
PROBE_SMILES = "C=O"
PROBE_NAME = "formaldehyde"
PROBE_TITLE = "formaldehyde"
ADDITIVE_TITLE = "tri-n-butylstannyl"
SYSTEM_NAME = "Pt_111_8x8_dft_tributylstannyl"
SURFACE_TYPE = PREFIX
DIAMETER_MARGIN_ANG = 0.25

RESULTS_ROOT = Path(f"results_{PREFIX}")
SUMMARY_CSV = RESULTS_ROOT / "probe_binding_summary.csv"


def _configure_script_logging() -> None:
    """Send metalsurfer logs to stdout for HPC log capture."""
    configure_logging(default_level="INFO")


def probe_config() -> AdsorptionConfig:
    """Formaldehyde placement settings. Placement count is autotuned."""
    return AdsorptionConfig(min_pbc_image_separation=8.0)


def _conformer_diameter(conformers: list[Atoms]) -> float:
    """Return the widest pairwise span among *conformers*, in Å."""
    widest = 0.0
    for conformer in conformers:
        positions = conformer.get_positions()
        for i, left in enumerate(positions):
            for right in positions[i + 1 :]:
                widest = max(widest, float(((left - right) ** 2).sum() ** 0.5))
    return widest


def separation_for_diameter(
    config: AdsorptionConfig, slab: Atoms, diameter: float
) -> float:
    """Return the largest image gap that still fits *diameter* in *slab*."""
    separation = float(config.min_pbc_image_separation)
    while separation > 0.0:
        repeat = compute_minimum_supercell(
            slab.cell.array,
            diameter,
            min_separation=separation,
        )
        if repeat == (1, 1):
            return separation
        separation = round(separation - 0.01, 2)
    return 0.0


def fit_image_separation(config: AdsorptionConfig, slab: Atoms) -> AdsorptionConfig:
    """Lower the formaldehyde image gap until the DFT cell is not expanded."""
    embedded = create_conformers_from_smiles(
        PROBE_SMILES,
        calculator=None,
        config=config,
    )
    if embedded is None:
        raise RuntimeError(f"No conformers embedded for {PROBE_SMILES!r}.")
    conformers, _energies = embedded
    diameter = _conformer_diameter(conformers)
    required = diameter + DIAMETER_MARGIN_ANG
    separation = separation_for_diameter(config, slab, required)
    if separation <= 0.0:
        raise SystemExit(
            f"{PROBE_NAME} span {diameter:.2f} A does not fit in the DFT cell "
            "without a repeat. Refusing to expand the cell."
        )
    if separation < float(config.min_pbc_image_separation):
        logging.getLogger(__name__).info(
            "%s span %.2f A; lowering min_pbc_image_separation from %.2f A to %.2f A",
            PROBE_NAME,
            diameter,
            config.min_pbc_image_separation,
            separation,
        )
    return replace(config, min_pbc_image_separation=separation)


def _assert_pt_prefix(atoms: Atoms) -> None:
    """Require the VASP element order: 256 Pt, then the stannyl."""
    symbols = atoms.get_chemical_symbols()
    if len(symbols) <= N_PT or symbols[:N_PT] != ["Pt"] * N_PT:
        raise SystemExit(
            f"{POSCAR_PATH} must start with {N_PT} Pt atoms; "
            f"found {len(symbols)} atoms."
        )
    if symbols[N_PT] != "Sn":
        raise SystemExit(
            f"{POSCAR_PATH} atom {N_PT} is {symbols[N_PT]!r}, expected Sn."
        )


def load_covered_slab(
    config: AdsorptionConfig,
) -> tuple[Substrate, Atoms]:
    """Load the DFT geometry and freeze every substrate atom.

    The returned freeze reference contains only the Pt prefix, which is what
    site enumeration uses. Its ``FixAtoms`` indices also cover the stannyl, and
    the optimizer clips those indices to the full substrate, so the DFT stannyl
    does not move while formaldehyde relaxes.
    """
    if not POSCAR_PATH.is_file():
        raise SystemExit(f"Missing DFT geometry: {POSCAR_PATH}")
    raw = read(POSCAR_PATH)
    if not isinstance(raw, Atoms):
        raise SystemExit(f"{POSCAR_PATH} did not parse as one structure.")
    _assert_pt_prefix(raw)
    covered = prepare_substrate(
        slab=raw,
        material_type="slab",
        config=config,
        results_dir=str(RESULTS_ROOT),
        slab_relaxation_mode="none",
        relax_top_layer=False,
    )
    _assert_pt_prefix(covered.atoms)
    freeze_reference = covered.atoms[:N_PT].copy()
    freeze_reference.set_constraint(FixAtoms(indices=list(range(len(covered.atoms)))))
    return covered, freeze_reference


def screen_formaldehyde(
    slab: Substrate, config: AdsorptionConfig, freeze_reference: Atoms
) -> bool:
    """Place and relax formaldehyde. Return whether any configuration was saved."""
    detailed = RESULTS_ROOT / "adsorption_energies_detailed.csv"
    before = _count_rows(detailed)
    campaign = run_adsorption(
        substrate=slab,
        molecules=[(PROBE_SMILES, PROBE_NAME)],
        config=config,
        surface_type=SURFACE_TYPE,
        system_name=SYSTEM_NAME,
        skip_existing=True,
        process_kwargs={"base_slab_for_frozen": freeze_reference},
    )
    print()
    print(
        campaign.format_summary(
            title=(
                f"Binding energy summary ({PROBE_TITLE} / {ADDITIVE_TITLE} / "
                "Pt(111) 8x8x4 DFT)"
            ),
            results_dir=str(RESULTS_ROOT),
        )
    )
    after = _count_rows(detailed)
    if after == before and campaign.total_configurations == 0:
        print(f"{PROBE_NAME}: existing results, skipped")
        return after is not None and after > 0
    if not after:
        logging.getLogger(__name__).error(
            "%s produced no saved configurations (total_configurations=%s)",
            PROBE_NAME,
            campaign.total_configurations,
        )
        return False
    return True


def _count_rows(path: Path) -> int | None:
    """Return the data-row count of a CSV, or None when the file is absent."""
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    return int(len(frame))


def _summary_value(path: Path, column: str) -> str:
    """Return one summary-CSV cell, or an empty string when it is missing."""
    if not path.is_file():
        return ""
    frame = pd.read_csv(path)
    if frame.empty or column not in frame.columns:
        return ""
    value = frame.iloc[0][column]
    if pd.isna(value):
        return ""
    return str(value)


def write_summary() -> None:
    """Write this script's formaldehyde placement summary. Does not load a model."""
    summary_path = RESULTS_ROOT / "adsorption_energy_summary.csv"
    n_configs = _summary_value(summary_path, "n_configurations")
    best = _summary_value(summary_path, "E_ads_best")
    mean = _summary_value(summary_path, "E_ads_mean")
    if n_configs == "":
        print(f"No formaldehyde summary at {summary_path}; nothing to write.")
        return
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "additive": "tributylstannyl",
                "probe": PROBE_NAME,
                "source_poscar": str(POSCAR_PATH),
                "n_probe_configs": n_configs,
                "probe_E_ads_best_eV": best,
                "probe_E_ads_mean_eV": mean,
            }
        ]
    ).to_csv(SUMMARY_CSV, index=False)
    print(f"Wrote {SUMMARY_CSV}")


def run() -> int:
    """Place formaldehyde on the fixed DFT stannyl slab."""
    _configure_script_logging()
    failed = False
    try:
        covered, freeze_reference = load_covered_slab(probe_config())
        config = fit_image_separation(probe_config(), covered.atoms)
        failed = not screen_formaldehyde(covered, config, freeze_reference)
    finally:
        write_summary()
    return 1 if failed else 0


def main() -> None:
    """Run formaldehyde placement, or rebuild the summary from saved CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Rewrite the summary CSV from saved campaign outputs.",
    )
    args = parser.parse_args()
    if args.summarize:
        write_summary()
        return
    sys.exit(run())


if __name__ == "__main__":
    main()
