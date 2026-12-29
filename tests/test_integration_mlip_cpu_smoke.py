"""Thin CPU integration smoke: real MLIP via process_molecule."""

import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.surface_prep import Substrate
from metalsurfer.workflow import calculate_reference_energies, process_molecule
from tests.conftest import (
    assert_energy_identity,
    assert_water_oh_hh_geometry,
    make_slab,
)
from tests.mlip_marks import MLIP_CPU_MARKS, load_uma

pytestmark = [*MLIP_CPU_MARKS, pytest.mark.hf_model]


def test_process_molecule_water_on_small_slab_cpu():
    config = AdsorptionConfig(
        model_name="uma-s-1p1",
        task_name="oc20",
        seed=42,
        num_conformers=1,
        num_placements=2,
        device="cpu",
        relaxation_steps=16,
        reference_optimization_steps=8,
        skip_topology_check=True,
        max_force_convergence=1.0,
        slab_relaxation_mode="none",
    )
    slab = Substrate(make_slab(nx=4, ny=4, n_layers=2), material_type="slab")

    calculator, ts_model = load_uma(config.model_name, config.device, config.task_name)
    ref = calculate_reference_energies(
        slab,
        calculator,
        ["water"],
        ["O"],
        ts_model=ts_model,
        config=config,
    )
    assert np.isfinite(ref.slab_energy)

    outcome = process_molecule(
        "O",
        "water",
        slab,
        calculator,
        ref,
        ts_model=ts_model,
        config=config,
        surface_type="cpu_smoke",
        skip_workload_autotune=True,
    )
    results = outcome.results
    assert len(results) >= 1

    for r in results:
        assert np.isfinite(r.energy_adsorption)
        assert -2.5 <= r.energy_adsorption <= 1.0
        assert 1.0 <= r.distance <= config.binding_distance_threshold
        assert_energy_identity(
            r,
            expected_slab=ref.slab_energy,
            expected_adsorbate=ref.molecule_energies["water"],
        )
        assert_water_oh_hh_geometry(r.atoms[len(slab.atoms) :])
