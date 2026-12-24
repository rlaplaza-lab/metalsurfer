"""Targeted regression tests for pre-v1.0.0 audit fixes."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from scipy.spatial import KDTree

from metalsurfer.campaign_schema import load_campaign_yaml
from metalsurfer.config import AdsorptionConfig, BOConfig
from metalsurfer.exceptions import OptimizationError
from metalsurfer.ml.bayesian import (
    build_cumulative_refit_surrogate,
    build_transfer_surrogate,
    select_initial_bo_indices,
)
from metalsurfer.ml.schema import PlacementRecord
from metalsurfer.models import PlacementSpec
from metalsurfer.placement.geometry import build_site_neighbor_table
from metalsurfer.placement.policy import (
    _stratified_sample,
    build_batch_placement_specs,
)
from metalsurfer.placement.site_classify import _side_label_from_normal
from metalsurfer.placement.site_coords import batch_clearances
from metalsurfer.result_paths import validate_safe_path_label
from metalsurfer.surface_prep import Substrate
from metalsurfer.surface_prep._surfaces import ensure_slab_z_alignment
from metalsurfer.workflow.composite import (
    _unwrapped_positions_and_com,
    assemble_joint_config_groups,
)
from metalsurfer.workflow.reference import calculate_reference_energies
from metalsurfer.workflow.saturation import run_saturation_screening
from metalsurfer.workflow.shared import resolve_saturation_activities
from tests.conftest import (
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
    place_molecule_on_slab,
)

pytestmark = pytest.mark.quick


@pytest.mark.parametrize("bad_label", ["a\x00b", "a\x1fb", "a\x7fb", "foo\nbar"])
def test_validate_safe_path_label_rejects_control_chars(bad_label: str) -> None:
    with pytest.raises(ValueError, match="control"):
        validate_safe_path_label(bad_label)


@pytest.mark.parametrize(
    "field_yaml",
    [
        "alloy_fraction: null",
        "adatom_coverage: null",
        "relax_top_layer: null",
        "enforce_top_layer_fraction: null",
    ],
)
def test_campaign_schema_rejects_null_non_optional_prepare_fields(
    tmp_path, field_yaml: str
) -> None:
    yml = tmp_path / "campaign.yaml"
    yml.write_text(
        f"""
campaign: adsorption
surface_type: cu111
molecules:
  - smiles: "O"
    name: water
substrate:
  slab_file: fake.xyz
  material_type: slab
  {field_yaml}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"must be a (number|bool)"):
        load_campaign_yaml(yml)


def test_placeholder_record_rejects_lean_to_flat_dict() -> None:
    spec = PlacementSpec(
        conformer_index=0,
        orientation_type="round",
        face_flip=False,
        en_atom_index=None,
        site_index=0,
        site_type="atop",
        tilt_deg=0.0,
        azimuth_deg=0.0,
        azimuth_in_plane_deg=0.0,
        z_fraction=0.5,
        placement_index=0,
    )
    rec = PlacementRecord.from_spec(
        spec, material_type="slab", molecule="water", smiles="O"
    )
    with pytest.raises(ValueError, match="spec_placeholder"):
        rec.to_flat_dict(include_provenance=False)
    rich = rec.to_flat_dict(include_provenance=True)
    assert rich["initial_site_source"] == "spec_placeholder"


def test_transfer_zero_weight_cap_short_circuits() -> None:
    rng = np.random.RandomState(0)
    cols = ["x_abs", "y_abs", "z_abs", "conformer_index"]
    X_cur = pd.DataFrame(rng.randn(6, 4), columns=cols)
    y_cur = rng.randn(6)
    X_prev = pd.DataFrame(rng.randn(5, 4), columns=cols)
    y_prev = rng.randn(5)

    res_sim = build_transfer_surrogate(
        X_cur, y_cur, X_prev, y_prev, n_estimators=5, weight_cap=0.0
    )
    assert res_sim.transfer_used_this_round is False
    assert res_sim.transfer_weight_share == 0.0

    res_cum = build_cumulative_refit_surrogate(
        X_cur,
        y_cur,
        X_prev,
        y_prev,
        surrogate="random_forest",
        n_estimators=5,
        weight_cap=0.0,
    )
    assert res_cum.transfer_used_this_round is False
    assert res_cum.transfer_weight_share == 0.0


def test_select_initial_bo_indices_skips_non_finite_seed() -> None:
    df = pd.DataFrame(
        {
            "x_abs": [np.nan, np.nan, 1.0, 4.0],
            "y_abs": [0.0, np.inf, 2.0, 5.0],
            "z_abs": [0.0, 0.0, 3.0, 6.0],
        }
    )
    picks = select_initial_bo_indices(df, 2, sampling="spread_xyz", random_state=0)
    assert set(picks) == {2, 3}


@pytest.mark.parametrize("bad_act", [np.bool_(True), True, None, float("nan")])
def test_resolve_saturation_activities_rejects_bool_and_none(bad_act) -> None:
    with pytest.raises(ValueError, match="saturation_activities"):
        resolve_saturation_activities(["water"], [bad_act])


def test_run_saturation_validates_multi_mol_joint_bo_before_bootstrap(
    monkeypatch,
) -> None:
    called = False

    def _boom(*_a, **_k):
        nonlocal called
        called = True
        raise AssertionError("bootstrap should not run")

    monkeypatch.setattr(
        "metalsurfer.workflow.saturation._bootstrap_screening_run", _boom
    )
    slab = Substrate(make_slab(), material_type="slab")
    cfg = AdsorptionConfig(
        multi_molecule_saturation=True,
        saturation_molecules_per_step=2,
        bo=BOConfig(initial_random=2, batch_size=2, total_batches=1),
    )
    with pytest.raises(ValueError, match="single-species only"):
        run_saturation_screening(
            slab,
            [("O", "water"), ("[H][H]", "h2")],
            cfg,
            bo_enabled=True,
            skip_existing=False,
        )
    assert called is False


def test_unwrapped_com_across_pbc_boundary() -> None:
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = np.array([True, True, False])
    pos = np.array([[0.2, 5.0, 10.0], [9.8, 5.0, 10.0]])
    _, com = _unwrapped_positions_and_com(pos, cell=cell, pbc=pbc)
    assert np.allclose(com, [0.0, 5.0, 10.0], atol=1e-6) or np.allclose(
        com, [10.0, 5.0, 10.0], atol=1e-6
    )


def test_assemble_joint_config_groups_preserves_phase_on_incomplete_pack(
    monkeypatch,
) -> None:
    from metalsurfer.workflow import composite as comp_mod

    slab = make_slab()
    poses = [
        make_screening_result(
            molecule="water",
            placement_id=i,
            energy_adsorption=-0.5,
            atoms=place_molecule_on_slab(slab, make_water()),
            slab_size=len(slab),
            distance=2.0,
            placement_descriptor=make_placement_descriptor(
                placement_id=i, site_index=i
            ),
        )
        for i in range(3)
    ]
    seen_phases: list[int] = []

    def _fake_grow(group, candidates, **kwargs):
        seen_phases.append(kwargs["count_phase"])
        if len(seen_phases) == 1:
            return [poses[0]], [0], kwargs["count_phase"] + 5
        return [poses[1], poses[2]], [0, 1], kwargs["count_phase"] + 1

    monkeypatch.setattr(comp_mod, "_grow_packed_group", _fake_grow)
    groups = assemble_joint_config_groups(
        poses,
        n_per_config=2,
        n_configs=1,
        slab_atoms=slab,
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert len(groups) == 1
    assert seen_phases == [0, 0]


def test_reference_energies_filters_non_finite_coords_and_reports_calc_failure(
    monkeypatch,
) -> None:
    class _StubCalc(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            super().calculate(atoms, properties, system_changes)
            if atoms is not None and len(atoms) == 1:
                raise RuntimeError("boom_calc")
            self.results = {"energy": -50.0}

    slab = make_slab()
    calc = _StubCalc()
    sub = Substrate(slab, material_type="slab")

    bad_conf = make_water()
    bad_pos = bad_conf.get_positions()
    bad_pos[0, 0] = np.nan
    bad_conf.set_positions(bad_pos)

    monkeypatch.setattr(
        "metalsurfer.workflow.reference.create_conformers_from_smiles",
        lambda *_a, **_k: ([bad_conf], [-10.0]),
    )
    with pytest.raises(OptimizationError, match="Failed to optimise"):
        calculate_reference_energies(
            sub,
            calc,
            ["water"],
            ["O"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_conformer_failure=True),
        )

    # Single-atom calculator error must not be mislabeled as missing UMA atom_refs.
    h_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    monkeypatch.setattr(
        "metalsurfer.workflow.reference.create_conformers_from_smiles",
        lambda *_a, **_k: ([h_atom], [0.0]),
    )
    with pytest.raises(OptimizationError, match="boom_calc"):
        calculate_reference_energies(
            sub,
            calc,
            ["H"],
            ["[H]"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_conformer_failure=True),
        )


def test_ensure_slab_z_alignment_left_handed_cell_no_false_vacuum_warning(
    caplog,
) -> None:
    slab = make_slab()
    # Explicitly bottom-anchor with 15 A top vacuum, then flip (a, b) handedness.
    pos = slab.get_positions()
    pos[:, 2] -= float(np.min(pos[:, 2]))
    slab.set_positions(pos, apply_constraint=False)
    cell = slab.get_cell().copy()
    cell[2] = np.array([0.0, 0.0, float(np.max(pos[:, 2])) + 15.0])
    cell[0], cell[1] = cell[1].copy(), cell[0].copy()  # flip handedness
    slab.set_cell(cell)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        ensure_slab_z_alignment(slab, min_top_vacuum=5.0)
    assert not any("more vacuum below" in r.message for r in caplog.records)

    # Upside-down left-handed slab (vacuum below atoms) must still warn.
    caplog.clear()
    inverted = slab.copy()
    inv_pos = inverted.get_positions()
    inv_pos[:, 2] += float(cell[2, 2]) - float(np.max(inv_pos[:, 2]))
    inverted.set_positions(inv_pos, apply_constraint=False)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        ensure_slab_z_alignment(inverted, min_top_vacuum=5.0)
    assert any("more vacuum below" in r.message for r in caplog.records)


def test_reciprocal_plane_spacings_handles_2d_reduced_basis() -> None:
    from metalsurfer._geom_pbc import reciprocal_plane_spacings

    # 60-degree 2D hexagonal basis of side 4 A: plane spacing = 4 * sin(60°) = 2*sqrt(3).
    basis_2d = np.array([[4.0, 0.0, 0.0], [2.0, 2.0 * np.sqrt(3.0), 0.0]])
    sp = reciprocal_plane_spacings(basis_2d)
    assert sp.shape == (2,)
    assert np.allclose(sp, 2.0 * np.sqrt(3.0))


def test_voronoi_extension_margin_matches_tree_coverage() -> None:
    from metalsurfer.placement.site_voronoi import generate_voronoi_void_sites

    cell = np.diag([10.0, 10.0, 20.0])
    pos = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 10.0]])
    _, _, _, _, ext_margin = generate_voronoi_void_sites(
        pos,
        cell,
        np.array([True, True, True]),
        symbols=["Cu", "Cu"],
        void_min_clearance=1.5,
    )
    # Smallest per-axis half-spacing is 5.0 A; dedup_tolerance default is 0.1 A -> 5.1 A.
    assert ext_margin <= 5.1 + 1e-9


def test_site_classify_side_label_deadband_and_batch_clearances_exact() -> None:
    cell = np.diag([10.0, 10.0, 20.0])
    # Horizontal step-edge normal stays unclassified (0).
    assert (
        _side_label_from_normal(
            np.array([1.0, 0.0, 1e-10]), material_type="slab", cell=cell
        )
        == 0
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, 1.0]), material_type="slab", cell=cell
        )
        == 1
    )
    assert (
        _side_label_from_normal(
            np.array([0.0, 0.0, -1.0]), material_type="slab", cell=cell
        )
        == -1
    )

    # Many tiny-radius atoms closer than one large-radius atom: exact clearance must find the big one.
    tiny_pts = np.column_stack([np.linspace(0.0, 0.2, 20), np.zeros(20), np.zeros(20)])
    big_pt = np.array([[1.0, 0.0, 0.0]])
    all_pts = np.vstack([tiny_pts, big_pt])
    radii = np.concatenate([np.full(20, 0.1), np.array([2.0])])
    q = np.array([[0.0, 0.0, 0.0]])
    clr = batch_clearances(q, KDTree(all_pts), radii, len(all_pts))
    expected = float(np.min(np.linalg.norm(all_pts - q, axis=1) - radii))
    assert np.isclose(clr[0], expected, atol=1e-9)


def test_policy_stratified_sample_small_pool_and_stream_flats_bounded() -> None:
    specs = [
        PlacementSpec(0, "flat", False, None, 0, "atop", 0.0, 0.0, 0.0, 0.0, 0),
        PlacementSpec(0, "flat", False, None, 0, "atop", 0.0, 0.0, 0.0, 1.0, 1),
        PlacementSpec(0, "flat", False, None, 1, "bridge", 0.0, 0.0, 0.0, 0.5, 2),
        PlacementSpec(0, "flat", False, None, 2, "hollow", 0.0, 0.0, 0.0, 0.5, 3),
    ]
    out = _stratified_sample(
        specs,
        10,
        seed=0,
        preferred_site_types=("hollow",),
        round_robin_sites=True,
    )
    assert len(out) == 4
    assert out[0].site_type == "hollow"

    # Huge product grid with a filter must return quickly within cap without hanging.
    huge_sites = list(range(300))
    built = build_batch_placement_specs(
        n_conformers=3,
        site_indices=huge_sites,
        site_type_for_index=lambda _i: "atop",
        shape="round",
        n_binders=1,
        flat_aromatic=False,
        parallel_fraction=0.5,
        n_desired=20,
        seed=42,
        filter_spec=lambda s: s.site_index % 2 == 0,
    )
    assert len(built) == 20
    assert all(s.site_index % 2 == 0 for s in built)


def test_site_neighbor_table_excludes_self_occupancy() -> None:
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.5, 0.0, 0.0]),
        2: np.array([5.0, 0.0, 0.0]),
    }
    table = build_site_neighbor_table(
        positions, np.diag([10.0, 10.0, 20.0]), [True, True, False]
    )
    assert table.count(0, {0}) == 0
    assert table.count(0, {0, 1}) == 1
