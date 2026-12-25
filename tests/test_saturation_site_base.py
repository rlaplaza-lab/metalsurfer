"""Saturation site-base cut vs freeze (index-explicit process_kwargs)."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from metalsurfer.campaigns import run_saturation, run_saturation_bo
from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import MultiMolSaturationRunResult, SaturationRunResult
from metalsurfer.optimization._optimize import (
    _clip_frozen_indices_to_slab,
)
from metalsurfer.placement.dissociative import _get_dissociative_site_pairs
from metalsurfer.placement.occupancy import existing_adsorbate_positions
from metalsurfer.surface_prep import Substrate
from metalsurfer.surface_prep.freeze import frozen_indices_from_constraints
from metalsurfer.workflow.saturation import resolve_saturation_slab_refs
from metalsurfer.workflow.shared import _build_surface_reference_slab

from .conftest import make_slab


def _covered_slab_with_suffix(n_suffix: int = 3) -> tuple[Atoms, int]:
    """Terrace + permanent suffix above the surface (index cut = terrace length)."""
    terrace = make_slab(symbol="Pt")
    z_top = float(np.max(terrace.get_positions()[:, 2]))
    xy0 = terrace.get_positions()[0, :2]
    suffix = Atoms(
        "C" * n_suffix,
        positions=[
            [xy0[0] + 0.3 * i, xy0[1] + 0.3 * i, z_top + 1.2 + 0.2 * i]
            for i in range(n_suffix)
        ],
    )
    covered = terrace + suffix
    covered.set_cell(terrace.get_cell())
    covered.set_pbc(terrace.get_pbc())
    covered.set_constraint(FixAtoms(indices=list(range(len(covered)))))
    return covered, len(terrace)


def test_resolve_default_bare_slab_parity(caplog):
    from metalsurfer.surface_prep import apply_surface_constraints

    slab = make_slab()
    slab.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    refs = resolve_saturation_slab_refs(slab, None)
    assert len(refs.site_base) == len(slab)
    assert len(refs.freeze_ref) == len(slab)
    assert len(refs.initial_slab) == len(slab)
    assert frozen_indices_from_constraints(refs.freeze_ref) == list(range(len(slab)))

    # Standard bare slab with unfrozen top layer must not warn about covered slab.
    bare = apply_surface_constraints(
        make_slab(nx=2, ny=2, n_layers=3), relax_top_layer=True, material_type="slab"
    )
    with caplog.at_level("WARNING", logger="metalsurfer.workflow.saturation"):
        bare_refs = resolve_saturation_slab_refs(bare, None)
    assert len(bare_refs.site_base) == len(bare)
    assert len(bare_refs.freeze_ref) == len(bare)
    assert not any("permanent covered slab" in r.message for r in caplog.records)


def test_resolve_site_n_keeps_freeze_on_full_covered():
    covered, n_terrace = _covered_slab_with_suffix()
    refs = resolve_saturation_slab_refs(covered, {"base_slab_for_sites_n": n_terrace})
    assert len(refs.site_base) == n_terrace
    assert len(refs.freeze_ref) == len(covered)
    assert frozen_indices_from_constraints(refs.freeze_ref) == list(range(len(covered)))


def test_resolve_site_atoms_and_n_must_agree():
    covered, n_terrace = _covered_slab_with_suffix()
    prefix = covered[:n_terrace].copy()
    with pytest.raises(ValueError, match="must equal"):
        resolve_saturation_slab_refs(
            covered,
            {
                "base_slab_for_sites": prefix,
                "base_slab_for_sites_n": n_terrace - 1,
            },
        )


def test_resolve_dual_use_freeze_only_sets_site_cut():
    covered, n_terrace = _covered_slab_with_suffix()
    freeze = covered[:n_terrace].copy()
    freeze.set_constraint(FixAtoms(indices=list(range(n_terrace))))
    refs = resolve_saturation_slab_refs(covered, {"base_slab_for_frozen": freeze})
    assert len(refs.site_base) == n_terrace
    assert len(refs.freeze_ref) == n_terrace


def test_resolve_freeze_override_with_site_n():
    covered, n_terrace = _covered_slab_with_suffix()
    freeze = covered.copy()
    freeze.set_constraint(FixAtoms(indices=list(range(len(covered)))))
    refs = resolve_saturation_slab_refs(
        covered,
        {
            "base_slab_for_sites_n": n_terrace,
            "base_slab_for_frozen": freeze,
        },
    )
    assert len(refs.site_base) == n_terrace
    assert len(refs.freeze_ref) == len(covered)
    assert frozen_indices_from_constraints(refs.freeze_ref) == list(range(len(covered)))


def test_hollow_pairs_recover_with_site_base_cut():
    covered, n_terrace = _covered_slab_with_suffix(n_suffix=8)
    config = AdsorptionConfig()
    pairs_full = _get_dissociative_site_pairs(covered, config, material_type="slab")
    site_base = covered[:n_terrace].copy()
    pairs_cut = _get_dissociative_site_pairs(
        covered,
        config,
        slab_for_sites=site_base,
        material_type="slab",
        existing_adsorbate_positions=existing_adsorbate_positions(site_base, covered),
    )
    assert len(pairs_cut) > 0
    # Cutting to site_base restricts pairs to pure terrace atoms and excludes suffix.
    assert all(idx < n_terrace for p in pairs_cut for idx in (*p.indices1, *p.indices2))
    assert any(
        idx >= n_terrace for p in pairs_full for idx in (*p.indices1, *p.indices2)
    )


def test_occupancy_includes_permanent_suffix_beyond_site_base():
    covered, n_terrace = _covered_slab_with_suffix(n_suffix=4)
    site_base = covered[:n_terrace].copy()
    slab_for_sites = _build_surface_reference_slab(
        covered, site_base, material_type="slab"
    )
    occ = existing_adsorbate_positions(slab_for_sites, covered)
    assert occ is not None
    assert len(occ) == 4


def test_freeze_mask_keeps_permanent_suffix_when_only_site_n():
    covered, n_terrace = _covered_slab_with_suffix()
    refs = resolve_saturation_slab_refs(covered, {"base_slab_for_sites_n": n_terrace})
    frozen = _clip_frozen_indices_to_slab(
        frozen_indices_from_constraints(refs.freeze_ref),
        slab_size=len(covered) + 2,
    )
    assert list(range(n_terrace, len(covered))) == [i for i in frozen if i >= n_terrace]
    assert set(range(len(covered))).issubset(set(frozen))


def test_run_saturation_forwards_process_kwargs(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_screening(**kwargs):
        captured.update(kwargs)
        return [
            SaturationRunResult(
                molecule="demo",
                steps=[],
                n_molecules_at_saturation=0,
                final_slab_atoms=make_slab(),
            )
        ]

    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        _fake_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        lambda *_a, **_k: None,
    )

    pk = {"base_slab_for_sites_n": 12}
    run_saturation(
        substrate=Substrate(make_slab(), material_type="slab"),
        molecules=[("C", "demo")],
        config=AdsorptionConfig(),
        surface_type="site_base_fwd",
        save_results=False,
        write_settings=False,
        skip_existing=False,
        process_kwargs=pk,
    )
    assert captured["process_kwargs"] == pk


def test_run_saturation_bo_forwards_process_kwargs(monkeypatch):
    captured: dict[str, object] = {}

    def _fake_screening(**kwargs):
        captured.update(kwargs)
        return [
            MultiMolSaturationRunResult(
                molecules=["demo"],
                steps=[],
                n_molecules_at_saturation=0,
                final_slab_atoms=make_slab(),
            )
        ]

    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        _fake_screening,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda *_a, **_k: None,
    )

    pk = {"base_slab_for_sites": make_slab()[:8].copy()}
    run_saturation_bo(
        substrate=Substrate(make_slab(), material_type="slab"),
        molecules=[("C", "demo")],
        config=AdsorptionConfig(),
        surface_type="site_base_bo_fwd",
        save_results=False,
        write_settings=False,
        skip_existing=False,
        process_kwargs=pk,
    )
    assert captured["bo_enabled"] is True
    assert captured["process_kwargs"] == pk


def test_resolve_rejects_out_of_range_site_n():
    covered, _n = _covered_slab_with_suffix()
    with pytest.raises(ValueError, match="base_slab_for_sites_n"):
        resolve_saturation_slab_refs(
            covered, {"base_slab_for_sites_n": len(covered) + 5}
        )


def test_resolve_rejects_mismatched_site_prefix_positions():
    covered, n_terrace = _covered_slab_with_suffix()
    bad = Atoms(
        covered.get_chemical_symbols()[:n_terrace],
        positions=covered.get_positions()[:n_terrace] + 1.0,
        cell=covered.get_cell(),
        pbc=covered.get_pbc(),
    )
    with pytest.raises(ValueError, match="must match"):
        resolve_saturation_slab_refs(covered, {"base_slab_for_sites": bad})


def test_resolve_validates_freeze_override_numpy_int_and_fixatoms_bounds():
    slab = make_slab(nx=2, ny=2)
    refs = resolve_saturation_slab_refs(
        slab, {"base_slab_for_sites_n": np.int64(len(slab) - 1)}
    )
    assert len(refs.site_base) == len(slab) - 1

    bad_freeze = slab.copy() + Atoms("O", positions=[[0.0, 0.0, 12.0]])
    with pytest.raises(ValueError, match=r"len\(base_slab_for_frozen\)"):
        resolve_saturation_slab_refs(
            slab,
            {
                "base_slab_for_sites_n": len(slab) - 1,
                "base_slab_for_frozen": bad_freeze,
            },
        )

    wrong_elem = slab[: len(slab) - 1].copy()
    wrong_elem[0].symbol = "Au" if wrong_elem[0].symbol != "Au" else "Pt"
    with pytest.raises(ValueError, match="base_slab_for_frozen atomic numbers"):
        resolve_saturation_slab_refs(
            slab,
            {
                "base_slab_for_sites_n": len(slab) - 1,
                "base_slab_for_frozen": wrong_elem,
            },
        )

    neg_ref = slab.copy()
    neg_ref.set_constraint(FixAtoms(indices=[-1, 0]))
    with pytest.raises(ValueError, match="negative index"):
        resolve_saturation_slab_refs(slab, {"base_slab_for_frozen": neg_ref})

    short_ref = slab[:4].copy()
    short_ref.set_constraint(FixAtoms(indices=[0, 1, 5]))
    with pytest.raises(ValueError, match=r"len\(base_slab_for_frozen\)"):
        resolve_saturation_slab_refs(slab, {"base_slab_for_frozen": short_ref})
