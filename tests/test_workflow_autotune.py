"""Workload autotuning: parallel-capacity-driven placement/BO budget resolution."""

from dataclasses import replace

import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig, BOConfig
from metalsurfer.optimization._optimize import ParallelCapacity
from metalsurfer.workflow import shared as shared_mod
from metalsurfer.workflow.shared import (
    needs_workload_autotune,
    resolve_workload_config,
)

_REPRESENTATIVE = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])


@pytest.mark.parametrize(
    "num_placements,initial_random,batch_size,bo,expected",
    [
        # Nothing pinned: always needs autotuning.
        (None, None, None, False, True),
        (None, None, None, True, True),
        # Placement count fixed, no BO: fully resolved.
        (12, None, None, False, False),
        # Placement count fixed but BO fields missing.
        (12, None, None, True, True),
        (12, 8, None, True, True),
        (12, None, 4, True, True),
        # Fully resolved BO workload.
        (12, 8, 4, True, False),
    ],
)
def test_needs_workload_autotune_truth_table(
    num_placements, initial_random, batch_size, bo, expected
):
    config = AdsorptionConfig(
        num_placements=num_placements,
        bo=BOConfig(initial_random=initial_random, batch_size=batch_size),
    )
    assert needs_workload_autotune(config, bo=bo) is expected


def test_resolve_workload_config_fills_all_fields_from_probed_capacity(monkeypatch):
    capacity_calls = []

    def _fake_capacity(ts_model, representative_atoms, config, *, frozen_indices):
        capacity_calls.append((len(representative_atoms), tuple(frozen_indices)))
        return ParallelCapacity(n_systems=7, max_memory_scaler=700.0)

    monkeypatch.setattr(
        shared_mod, "estimate_parallel_relaxation_capacity", _fake_capacity
    )
    config = AdsorptionConfig()  # all three fields None

    resolved = resolve_workload_config(
        config,
        ts_model=object(),
        representative_atoms=_REPRESENTATIVE,
        frozen_indices=[0],
        bo_enabled=True,
    )

    assert capacity_calls == [(len(_REPRESENTATIVE), (0,))]
    assert resolved.num_placements == 7
    assert resolved.bo.initial_random == 7
    assert resolved.bo.batch_size == 7
    assert resolved.autobatcher_max_memory_scaler == 700.0
    # The input config must stay untouched (functional update).
    assert config.num_placements is None
    assert config.bo.initial_random is None
    assert config.autobatcher_max_memory_scaler is None


@pytest.mark.parametrize(
    (
        "cfg_kwargs",
        "expected_num",
        "expected_init",
        "expected_batch",
        "expected_scaler",
    ),
    [
        (
            {"num_placements": 3, "bo": BOConfig(initial_random=5, batch_size=None)},
            3,
            5,
            9,
            90.0,
        ),
        (
            {
                "autobatcher_max_memory_scaler": 500.0,
                "bo": BOConfig(batch_size=None),
            },
            9,
            9,
            9,
            500.0,
        ),
    ],
    ids=["fills_only_missing", "keeps_explicit_scaler"],
)
def test_resolve_workload_config_respects_explicit_fields(
    monkeypatch,
    cfg_kwargs,
    expected_num,
    expected_init,
    expected_batch,
    expected_scaler,
):
    monkeypatch.setattr(
        shared_mod,
        "estimate_parallel_relaxation_capacity",
        lambda *a, **k: ParallelCapacity(n_systems=9, max_memory_scaler=90.0),
    )
    resolved = resolve_workload_config(
        AdsorptionConfig(**cfg_kwargs),
        ts_model=object(),
        representative_atoms=_REPRESENTATIVE,
        frozen_indices=[],
        bo_enabled=True,
    )
    assert resolved.num_placements == expected_num
    assert resolved.bo.initial_random == expected_init
    assert resolved.bo.batch_size == expected_batch
    assert resolved.autobatcher_max_memory_scaler == expected_scaler


def test_resolve_workload_config_noop_returns_input_unchanged():
    config = AdsorptionConfig(num_placements=4)
    resolved = resolve_workload_config(
        config,
        ts_model=object(),
        representative_atoms=_REPRESENTATIVE,
        frozen_indices=[],
        bo_enabled=False,
    )
    assert resolved is config


def test_resolve_workload_from_geometry_forwards_site_and_freeze_context(monkeypatch):
    """Geometry workload resolution must plumb pre-resolved site/freeze context into capacity probe."""
    sentinel_site_context = object()
    recorded: dict[str, object] = {}

    def _fake_representative(
        conformers,
        slab_atoms,
        slab_for_sites,
        config,
        smiles,
        *,
        material_type="slab",
        site_context,
        conformer_energies=None,
    ):
        del material_type
        recorded["site_context_is_sentinel"] = site_context is sentinel_site_context
        recorded["smiles"] = smiles
        return _REPRESENTATIVE

    monkeypatch.setattr(
        shared_mod, "build_representative_relaxation_atoms", _fake_representative
    )
    monkeypatch.setattr(
        shared_mod,
        "estimate_parallel_relaxation_capacity",
        lambda *a, **k: ParallelCapacity(n_systems=11, max_memory_scaler=110.0),
    )

    water = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.9, 0.0]])
    resolved = shared_mod.resolve_workload_from_geometry(
        replace(AdsorptionConfig(), num_placements=None),
        ts_model=object(),
        conformers=[water],
        slab_atoms=water,  # plumbing is fully mocked; identity suffices
        slab_for_sites=water,
        smiles="O",
        freeze_ref=None,
        bo_enabled=False,
        material_type="slab",
        site_context=sentinel_site_context,  # type: ignore[arg-type]
    )

    assert recorded["smiles"] == "O"
    assert recorded["site_context_is_sentinel"] is True
    assert resolved.num_placements == 11
    assert resolved.autobatcher_max_memory_scaler == 110.0


def test_build_representative_combined_atoms_fallback_slab_and_porous(monkeypatch):
    import numpy as np

    from metalsurfer.placement.site_context import SiteContext
    from metalsurfer.workflow import shared as shared_mod

    from .conftest import make_slab, make_water

    monkeypatch.setattr(shared_mod, "enumerate_placement_specs", lambda *_a, **_k: [])
    slab = make_slab()
    water = make_water()
    cfg = AdsorptionConfig()
    empty_ctx = SiteContext(sites=[], use_sites=False, source="no_sites")
    comb_slab = shared_mod.build_representative_relaxation_atoms(
        [water], slab, slab, cfg, "O", material_type="slab", site_context=empty_ctx
    )
    assert len(comb_slab) == len(slab) + len(water)
    assert np.all(np.isfinite(comb_slab.get_positions()))
    assert list(comb_slab.get_pbc()) == [True, True, True]
    assert float(comb_slab.get_positions()[len(slab) :, 2].mean()) > float(
        slab.get_positions()[:, 2].max()
    )

    porous = slab.copy()
    porous.set_pbc([True, True, True])
    comb_por = shared_mod.build_representative_relaxation_atoms(
        [water],
        porous,
        porous,
        cfg,
        "O",
        material_type="porous",
        site_context=empty_ctx,
    )
    assert len(comb_por) == len(porous) + len(water)
    assert np.all(np.isfinite(comb_por.get_positions()))
    assert list(comb_por.get_pbc()) == [True, True, True]
