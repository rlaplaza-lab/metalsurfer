#!/usr/bin/env python3
"""Generate high-placement, non-BO saturation data for iMes NHC on defected Ag(111).

Same workflow as ``scripts/imes_nhc_ag111_pristine_saturation_raw.py``, with Ag adatom
defects (for HPC batch jobs).

Purpose:
- Create an irregular Ag(111) surface by depositing extra Ag adatoms (defects).
- Run saturation screening with BO disabled so each step is sampled without BO bias.
- Tag the carbene carbon ``[C-:1]`` so EN-down sampling prioritizes C–surface bonds.
- Write ``results_<surface>/`` per ``AdsorptionConfig`` (see ``docs/guides/architecture.rst``).
"""

import logging

from metalsurfer import AdsorptionConfig, configure_logging, run_saturation
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.surface_prep import prepare_substrate, resize_substrate_for_molecule

SURFACE_TYPE = "imes_nhc_ag111_defects_saturation_raw"
RESULTS_DIR = f"results_{SURFACE_TYPE}"
# ``[C-:1]`` tags the carbene carbon so EN-down sampling prioritizes C–surface bonds.
IMES_NHC_SMILES = "CC1=CC(C)=CC(C)=C1N2[C-:1]N(C3=C(C)CC(C)=CC3C)C=C2"

logger = logging.getLogger(__name__)


def main():
    configure_logging(default_level="INFO")
    config = AdsorptionConfig(
        num_conformers=20,
        num_placements=1000,
        relaxation_steps=230,
        slab_relaxation_steps=250,
        save_benchmark_dataset=True,
    )

    slab = prepare_substrate(
        bulk_id="mp-124",
        miller_indices=(1, 1, 1),
        supercell=(3, 3, 1),
        adatom_symbol="Ag",
        adatom_coverage=0.20,
        config=config,
        results_dir=RESULTS_DIR,
        adatom_relaxation_mode="ionic_only",
        material_type="slab",
    )
    logger.info("Defected Ag(111) slab atoms: %d", len(slab.atoms))

    conformer_pack = create_conformers_from_smiles(IMES_NHC_SMILES, config=config)
    if conformer_pack is None:
        logger.error("Conformer generation failed for iMes NHC.")
        return 1
    conformers, _ = conformer_pack
    slab = resize_substrate_for_molecule(slab, conformers, config)
    logger.info("Resized defected Ag(111) slab atoms: %d", len(slab.atoms))

    campaign = run_saturation(
        substrate=slab,
        molecules=[(IMES_NHC_SMILES, "imes_nhc")],
        config=config,
        surface_type=SURFACE_TYPE,
    )

    if not campaign.runs:
        logger.error("No saturation results produced.")
        if campaign.failure_summary:
            logger.error(campaign.format_failure_summary())
        return 1

    print(
        campaign.format_completion(
            label="iMes NHC saturation on defected Ag(111)",
            results_dir=RESULTS_DIR,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
