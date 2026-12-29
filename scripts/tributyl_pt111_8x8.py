#!/usr/bin/env python3
"""Adsorbate screening on a DFT tri-n-butyl{germyl,stannyl} / Pt(111) 8x8x4 slab.

Loads a user-supplied VASP POSCAR (selective dynamics: 256 Pt atoms followed by
one DFT-optimized tri-n-butylgermyl or tri-n-butylstannyl additive). The slab
and additive are held fixed while the probe molecule (ethylene or formaldehyde)
is placed and relaxed.

Run from the repository root:

    python scripts/tributyl_pt111_8x8.py --additive germyl --probe ethylene --poscar path/to/POSCAR_Ge
    python scripts/tributyl_pt111_8x8.py --additive stannyl --probe formaldehyde --poscar path/to/POSCAR_Sn --summarize

``num_placements`` is left unset so metalsurfer sizes the batch to the GPU.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
from ase import Atoms
from ase.io import read

from metalsurfer import (
    AdsorptionConfig,
    configure_logging,
    prepare_substrate,
    run_adsorption,
)
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.surface_prep import Substrate, compute_minimum_supercell

N_PT = 256
DIAMETER_MARGIN_ANG = 0.25


@dataclass(frozen=True)
class _AdditiveSpec:
    name: str
    title: str
    element: str
    default_poscar: Path


@dataclass(frozen=True)
class _ProbeSpec:
    name: str
    title: str
    smiles: str


_ADDITIVES: dict[str, _AdditiveSpec] = {
    "germyl": _AdditiveSpec(
        name="tributylgermyl",
        title="tri-n-butylgermyl",
        element="Ge",
        default_poscar=Path("structures/POSCAR_Ge"),
    ),
    "stannyl": _AdditiveSpec(
        name="tributylstannyl",
        title="tri-n-butylstannyl",
        element="Sn",
        default_poscar=Path("structures/POSCAR_Sn"),
    ),
}

_PROBES: dict[str, _ProbeSpec] = {
    "ethylene": _ProbeSpec(name="ethylene", title="ethylene", smiles="C=C"),
    "formaldehyde": _ProbeSpec(name="formaldehyde", title="formaldehyde", smiles="C=O"),
}


def probe_config() -> AdsorptionConfig:
    """Default probe placement settings (placement count is autotuned)."""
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


def fit_image_separation(
    config: AdsorptionConfig, slab: Atoms, probe: _ProbeSpec
) -> AdsorptionConfig:
    """Lower the probe image gap until the DFT cell is not expanded."""
    embedded = create_conformers_from_smiles(
        probe.smiles,
        calculator=None,
        config=config,
    )
    if embedded is None:
        raise RuntimeError(f"No conformers embedded for {probe.smiles!r}.")
    conformers, _energies = embedded
    diameter = _conformer_diameter(conformers)
    required = diameter + DIAMETER_MARGIN_ANG
    separation = separation_for_diameter(config, slab, required)
    if separation <= 0.0:
        raise SystemExit(
            f"{probe.name} span {diameter:.2f} A does not fit in the DFT cell "
            "without a repeat. Refusing to expand the cell."
        )
    if separation < float(config.min_pbc_image_separation):
        logging.getLogger(__name__).info(
            "%s span %.2f A; lowering min_pbc_image_separation from %.2f A to %.2f A",
            probe.name,
            diameter,
            config.min_pbc_image_separation,
            separation,
        )
    return replace(config, min_pbc_image_separation=separation)


def _assert_pt_prefix(atoms: Atoms, poscar_path: Path, element: str) -> None:
    """Require the VASP element order: 256 Pt, then the additive anchor atom."""
    symbols = atoms.get_chemical_symbols()
    if len(symbols) <= N_PT or symbols[:N_PT] != ["Pt"] * N_PT:
        raise SystemExit(
            f"{poscar_path} must start with {N_PT} Pt atoms; "
            f"found {len(symbols)} atoms."
        )
    if symbols[N_PT] != element:
        raise SystemExit(
            f"{poscar_path} atom {N_PT} is {symbols[N_PT]!r}, expected {element}."
        )


def load_covered_slab(
    config: AdsorptionConfig,
    *,
    poscar_path: Path,
    additive: _AdditiveSpec,
    results_root: Path,
) -> tuple[Substrate, Atoms]:
    """Load the DFT geometry and freeze every substrate atom via ``prepare_substrate``."""
    if not poscar_path.is_file():
        raise SystemExit(
            f"Missing DFT geometry: {poscar_path}. "
            "Pass --poscar PATH pointing to your local VASP POSCAR file."
        )
    raw = read(poscar_path)
    if not isinstance(raw, Atoms):
        raise SystemExit(f"{poscar_path} did not parse as one structure.")
    _assert_pt_prefix(raw, poscar_path, additive.element)
    covered = prepare_substrate(
        slab=raw,
        material_type="slab",
        config=config,
        results_dir=str(results_root),
        slab_relaxation_mode="none",
        relax_top_layer=False,
    )
    _assert_pt_prefix(covered.atoms, poscar_path, additive.element)
    site_reference = covered.atoms[:N_PT].copy()
    return covered, site_reference


def _count_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    return int(len(pd.read_csv(path)))


def _summary_value(path: Path, column: str) -> str:
    if not path.is_file():
        return ""
    frame = pd.read_csv(path)
    if frame.empty or column not in frame.columns:
        return ""
    value = frame.iloc[0][column]
    return "" if pd.isna(value) else str(value)


def screen_probe(
    slab: Substrate,
    config: AdsorptionConfig,
    site_reference: Atoms,
    *,
    additive: _AdditiveSpec,
    probe: _ProbeSpec,
    results_root: Path,
    surface_type: str,
) -> bool:
    """Place and relax *probe*. Return whether any configuration was saved."""
    detailed = results_root / "adsorption_energies_detailed.csv"
    before = _count_rows(detailed)
    campaign = run_adsorption(
        substrate=slab,
        molecules=[(probe.smiles, probe.name)],
        config=config,
        surface_type=surface_type,
        system_name=f"Pt_111_8x8_dft_{additive.name}",
        skip_existing=True,
        process_kwargs={"base_slab_for_sites": site_reference},
    )
    print()
    print(
        campaign.format_summary(
            title=(
                f"Binding energy summary ({probe.title} / {additive.title} / "
                "Pt(111) 8x8x4 DFT)"
            ),
            results_dir=str(results_root),
        )
    )
    after = _count_rows(detailed)
    if after == before and campaign.total_configurations == 0:
        print(f"{probe.name}: existing results, skipped")
        return after is not None and after > 0
    if not after:
        logging.getLogger(__name__).error(
            "%s produced no saved configurations (total_configurations=%s)",
            probe.name,
            campaign.total_configurations,
        )
        return False
    return True


def write_summary(
    *,
    additive: _AdditiveSpec,
    probe: _ProbeSpec,
    poscar_path: Path,
    results_root: Path,
) -> None:
    """Write the compact probe summary CSV without loading a model."""
    summary_path = results_root / "adsorption_energy_summary.csv"
    n_configs = _summary_value(summary_path, "n_configurations")
    best = _summary_value(summary_path, "E_ads_best")
    mean = _summary_value(summary_path, "E_ads_mean")
    if n_configs == "":
        print(f"No {probe.name} summary at {summary_path}; nothing to write.")
        return
    results_root.mkdir(parents=True, exist_ok=True)
    out_csv = results_root / "probe_binding_summary.csv"
    pd.DataFrame(
        [
            {
                "additive": additive.name,
                "probe": probe.name,
                "source_poscar": str(poscar_path),
                "n_probe_configs": n_configs,
                "probe_E_ads_best_eV": best,
                "probe_E_ads_mean_eV": mean,
            }
        ]
    ).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")


def main() -> None:
    """Run probe placement on a fixed DFT additive/Pt(111) slab, or summarize."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--additive",
        choices=sorted(_ADDITIVES),
        default="germyl",
        help="Surface additive species on Pt(111) (default: germyl).",
    )
    parser.add_argument(
        "--probe",
        choices=sorted(_PROBES),
        default="ethylene",
        help="Probe adsorbate to screen (default: ethylene).",
    )
    parser.add_argument(
        "--poscar",
        type=Path,
        default=None,
        help=(
            "Path to the local DFT VASP POSCAR (256 Pt + additive). "
            "Defaults to structures/POSCAR_Ge or structures/POSCAR_Sn."
        ),
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Rewrite the summary CSV from saved campaign outputs.",
    )
    args = parser.parse_args()

    additive = _ADDITIVES[args.additive]
    probe = _PROBES[args.probe]
    poscar_path = args.poscar if args.poscar is not None else additive.default_poscar
    prefix = f"{additive.name}_{probe.name}_pt111_8x8"
    results_root = Path(f"results_{prefix}")

    if args.summarize:
        write_summary(
            additive=additive,
            probe=probe,
            poscar_path=poscar_path,
            results_root=results_root,
        )
        return

    configure_logging(default_level="INFO")
    failed = False
    try:
        base_cfg = probe_config()
        covered, site_reference = load_covered_slab(
            base_cfg,
            poscar_path=poscar_path,
            additive=additive,
            results_root=results_root,
        )
        config = fit_image_separation(base_cfg, covered.atoms, probe)
        failed = not screen_probe(
            covered,
            config,
            site_reference,
            additive=additive,
            probe=probe,
            results_root=results_root,
            surface_type=prefix,
        )
    finally:
        write_summary(
            additive=additive,
            probe=probe,
            poscar_path=poscar_path,
            results_root=results_root,
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
