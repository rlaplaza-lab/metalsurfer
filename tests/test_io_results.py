"""Tests for the io_results merge helper and related result-writing behaviour."""

import errno
import json
import logging
import os
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.io import read

from metalsurfer.config import AdsorptionConfig
from metalsurfer.io_results import (
    _merge_and_write_csv,
    _merge_preserving_existing_molecules,
    _write_clean_xyz,
    _write_run_metadata_file,
    _write_saturation_step_xyz,
    _write_site_overlay_xyz,
    save_molecule_results,
    save_saturation_results,
    save_summary_results,
)
from metalsurfer.models import (
    SaturationStepResult,
    ScreeningRunResult,
    build_molecule_summary,
)
from metalsurfer.result_paths import SATURATION_SUMMARY_CSV

from .conftest import (
    assert_paths_exist,
    make_placement_descriptor,
    make_screening_result,
    make_slab,
    make_water,
    place_molecule_on_slab,
)
from .factories import make_saturation_run


def _tiny_cu_slab() -> Atoms:
    return make_slab(nx=2, ny=2, n_layers=2, symbol="Cu")


def test_empty_saturation_summary_rows_do_not_truncate_existing_csv(tmp_path):
    """Empty summary_rows must not wipe saturation_summary.csv (skip_existing DB)."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    path = results_dir / SATURATION_SUMMARY_CSV
    prior = pd.DataFrame(
        [
            {"molecules": "water", "n": 1},
            {"molecules": "ethanol", "n": 2},
        ]
    )
    prior.to_csv(path, index=False)

    _merge_and_write_csv(path, [], key_col=None)

    surviving = pd.read_csv(path)
    assert set(surviving["molecules"]) == {"water", "ethanol"}
    assert surviving["n"].tolist() == [1, 2]


def test_merge_preserves_molecules_absent_from_the_new_run(tmp_path):
    """Regression: ``skip_existing`` read the same CSV that was truncated.

    Run 1 wrote {A, B}; run 2 skipped A and B (already present) and then
    overwrote the file with only {C}, permanently losing A and B.
    """

    path = tmp_path / "adsorption_energies_detailed.csv"
    pd.DataFrame(
        [{"molecule": "A", "E_ads": -1.0}, {"molecule": "B", "E_ads": -2.0}]
    ).to_csv(path, index=False)

    merged = _merge_preserving_existing_molecules(
        path, pd.DataFrame([{"molecule": "C", "E_ads": -3.0}])
    )
    assert set(merged["molecule"]) == {"A", "B", "C"}

    # Multi-mol saturation summaries key on ``molecules``.
    multi_path = tmp_path / "saturation_summary.csv"
    pd.DataFrame(
        [
            {"molecules": "water_CO2", "n": 1},
            {"molecules": "ethanol_methanol", "n": 2},
        ]
    ).to_csv(multi_path, index=False)
    multi_merged = _merge_preserving_existing_molecules(
        multi_path,
        pd.DataFrame([{"molecules": "water_CO2", "n": 3}]),
        key_col="molecules",
    )
    assert set(multi_merged["molecules"]) == {"water_CO2", "ethanol_methanol"}
    assert multi_merged.loc[multi_merged["molecules"] == "water_CO2", "n"].tolist() == [
        3
    ]


def test_merge_replaces_rows_for_recomputed_molecules(tmp_path):
    path = tmp_path / "summary.csv"
    pd.DataFrame(
        [{"molecule": "A", "E_ads": -1.0}, {"molecule": "B", "E_ads": -2.0}]
    ).to_csv(path, index=False)

    merged = _merge_preserving_existing_molecules(
        path, pd.DataFrame([{"molecule": "A", "E_ads": -9.0}])
    )
    assert set(merged["molecule"]) == {"A", "B"}
    assert merged.loc[merged["molecule"] == "A", "E_ads"].tolist() == [-9.0]
    assert merged.loc[merged["molecule"] == "B", "E_ads"].tolist() == [-2.0]


def test_merge_raises_when_existing_file_is_corrupt(tmp_path):
    path = tmp_path / "summary.csv"
    # Truncated quoted field → ParserError (null-byte text can still parse).
    corrupt = 'a,b\n"unterminated,water\n'
    path.write_text(corrupt)
    new = pd.DataFrame([{"molecule": "C", "E_ads": -3.0}])
    with pytest.raises(OSError, match="unreadable"):
        _merge_preserving_existing_molecules(path, new)
    assert path.read_text() == corrupt


def test_merge_warns_when_existing_lacks_key_column(tmp_path, caplog):
    path = tmp_path / "summary.csv"
    pd.DataFrame([{"label": "A", "E_ads": -1.0}, {"label": "B", "E_ads": -2.0}]).to_csv(
        path, index=False
    )
    new = pd.DataFrame([{"molecule": "C", "E_ads": -3.0}])
    with caplog.at_level(logging.WARNING):
        merged = _merge_preserving_existing_molecules(path, new)
    assert set(merged["molecule"]) == {"C"}
    assert "dropping 2 prior row(s)" in caplog.text


def test_write_run_metadata_replaces_corrupt_json(tmp_path, caplog):
    """Truncated run_metadata.json must not crash the final metadata write."""
    path = tmp_path / "run_metadata.json"
    path.write_text('{"timestamp": "partial", "config": ')  # truncated
    with caplog.at_level(logging.WARNING):
        written = _write_run_metadata_file(tmp_path, {"surface_type": "test", "n": 1})
    assert written == path
    payload = json.loads(path.read_text())
    assert payload["surface_type"] == "test"
    assert payload["n"] == 1
    assert "Could not read existing" in caplog.text


def test_merge_unions_columns_across_schema_versions(tmp_path):
    path = tmp_path / "detailed.csv"
    pd.DataFrame([{"molecule": "A", "E_ads": -1.0}]).to_csv(path, index=False)

    merged = _merge_preserving_existing_molecules(
        path,
        pd.DataFrame([{"molecule": "B", "E_ads": -2.0, "new_column": 1.0}]),
    )
    assert set(merged.columns) == {"molecule", "E_ads", "new_column"}
    assert set(merged["molecule"]) == {"A", "B"}
    # The pre-existing row must not have acquired a bogus value.
    assert pd.isna(merged.loc[merged["molecule"] == "A", "new_column"]).all()
    # Round-trip through JSON must preserve the merged schema and values.
    payload = json.loads(json.dumps(merged.to_dict(orient="records"), default=str))
    by_mol = {rec["molecule"]: float(rec["E_ads"]) for rec in payload}
    assert by_mol == {"A": -1.0, "B": -2.0}


def test_write_clean_xyz_drops_stale_adsorbate_info(tmp_path):
    """Slabs built via ase.build carry stale ``adsorbate_info``; writing must not warn.

    ``ase.io.extxyz`` warns and drops an unhashable ``adsorbate_info`` on write, so
    ``_write_clean_xyz`` pops it first.
    """
    slab = fcc111("Cu", size=(2, 2, 3), a=3.6, vacuum=5.0)
    assert "adsorbate_info" in slab.info

    out = tmp_path / "slab.xyz"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _write_clean_xyz(slab, str(out))

    adsorbate_warnings = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "adsorbate_info" in str(w.message)
    ]
    assert not adsorbate_warnings

    assert out.exists()
    read_back = read(str(out))
    assert len(read_back) == len(slab)


def test_write_site_overlay_xyz_appends_z0_markers(tmp_path):
    import numpy as np

    slab = _tiny_cu_slab()
    n_slab = len(slab)
    markers = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=float)
    out = tmp_path / "sites.xyz"
    _write_site_overlay_xyz(slab, markers, out)

    read_back = read(str(out))
    assert isinstance(read_back, Atoms)
    assert len(read_back) == n_slab + 2
    numbers = read_back.get_atomic_numbers()
    assert np.all(numbers[n_slab:] == 0)
    np.testing.assert_allclose(read_back.get_positions()[n_slab:], markers)
    np.testing.assert_allclose(read_back.cell, slab.cell)


def test_write_debug_site_overlays_step_suffix(tmp_path):
    import numpy as np

    from metalsurfer.io_results import _write_debug_site_overlays

    slab = _tiny_cu_slab()
    markers = np.array([[1.0, 2.0, 3.0]], dtype=float)
    _write_debug_site_overlays(
        slab,
        plugin_xyz=markers,
        final_xyz=markers,
        xyz_dir=tmp_path,
        step=2,
    )
    assert (tmp_path / "sites_plugin_step002.xyz").exists()
    assert (tmp_path / "sites_final_step002.xyz").exists()
    assert not (tmp_path / "sites_plugin.xyz").exists()


def test_write_site_overlay_xyz_empty_positions_writes_substrate_only(tmp_path):
    import numpy as np

    slab = _tiny_cu_slab()
    out = tmp_path / "empty_sites.xyz"
    _write_site_overlay_xyz(slab, np.empty((0, 3), dtype=float), out)
    read_back = read(str(out))
    assert len(read_back) == len(slab)


def test_write_saturation_step_xyz_link_falls_back_on_exdev(tmp_path):
    slab = _tiny_cu_slab()
    best = make_screening_result(
        atoms=slab, energy_adsorption=-1.0, slab_size=len(slab)
    )
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()

    def _exdev_link(src, dst):
        raise OSError(errno.EXDEV, "cross-device")

    with patch("metalsurfer.io_results.os.link", side_effect=_exdev_link):
        _write_saturation_step_xyz(best, str(mol_dir), step=1)

    primary_path = mol_dir / "step_001_best_slab.xyz"
    energy_path = mol_dir / "step_001_Eads_-1.0000.xyz"
    assert primary_path.exists()
    assert energy_path.exists()
    assert energy_path.read_text() == primary_path.read_text()
    assert len(read(str(energy_path))) == len(slab)


def test_write_saturation_step_xyz_replace_keeps_energy_path_visible(tmp_path):
    """Replacing an existing energy-tagged XYZ must not unlink before the new link."""
    slab = _tiny_cu_slab()
    best = make_screening_result(
        atoms=slab, energy_adsorption=-1.0, slab_size=len(slab)
    )
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()
    energy_path = mol_dir / "step_001_Eads_-1.0000.xyz"
    energy_path.write_text("stale\n")

    seen_missing = False
    real_replace = os.replace

    def _tracking_replace(src, dst):
        nonlocal seen_missing
        if str(dst) == str(energy_path) and not energy_path.exists():
            seen_missing = True
        return real_replace(src, dst)

    with patch("metalsurfer.io_results.os.replace", side_effect=_tracking_replace):
        _write_saturation_step_xyz(best, str(mol_dir), step=1)

    assert energy_path.exists()
    assert not seen_missing


def test_write_saturation_step_xyz_link_reraises_unexpected_oserror(tmp_path):
    slab = _tiny_cu_slab()
    best = make_screening_result(
        atoms=slab, energy_adsorption=-1.0, slab_size=len(slab)
    )
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()

    def _eio_link(src, dst):
        raise OSError(errno.EIO, "io error")

    with (
        patch("metalsurfer.io_results.os.link", side_effect=_eio_link),
        pytest.raises(OSError) as exc_info,
    ):
        _write_saturation_step_xyz(best, str(mol_dir), step=1)
    assert exc_info.value.errno == errno.EIO


def test_write_saturation_step_xyz_rerun_preserves_external_hardlink_inode_and_cleans_stale(
    tmp_path,
):
    """Reruns allocate a fresh inode (never clobbering hard links) and remove stale Eads files."""
    slab1 = _tiny_cu_slab()
    best1 = make_screening_result(
        atoms=slab1, energy_adsorption=-1.0, slab_size=len(slab1)
    )
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()

    _write_saturation_step_xyz(best1, str(mol_dir), step=1)
    primary = mol_dir / "step_001_best_slab.xyz"
    first_eads = mol_dir / "step_001_Eads_-1.0000.xyz"
    assert primary.stat().st_ino == first_eads.stat().st_ino
    first_inode = first_eads.stat().st_ino
    first_text = first_eads.read_text(encoding="utf-8")

    # Hold an external hard link to the first run's file to verify in-place mutation never occurs.
    snapshot_link = tmp_path / "snapshot_run1.xyz"
    os.link(first_eads, snapshot_link)

    slab2 = slab1.copy()
    slab2.positions[0, 2] += 0.45
    best2 = make_screening_result(
        atoms=slab2, energy_adsorption=-1.5, slab_size=len(slab2)
    )
    _write_saturation_step_xyz(best2, str(mol_dir), step=1)

    second_eads = mol_dir / "step_001_Eads_-1.5000.xyz"
    assert second_eads.exists()
    assert not first_eads.exists()
    assert primary.stat().st_ino == second_eads.stat().st_ino
    assert primary.stat().st_ino != first_inode
    assert snapshot_link.stat().st_ino == first_inode
    assert snapshot_link.read_text(encoding="utf-8") == first_text
    assert primary.read_text(encoding="utf-8") != first_text


def test_merge_preserves_na_and_numeric_molecule_names_and_multi_mol_rows(tmp_path):
    """Molecule names 'NA' and '101' stay strings and single-mol merges keep multi-mol rows."""
    path = tmp_path / "summary.csv"
    pd.DataFrame(
        [
            {"molecule": "NA", "E_ads": -1.0},
            {"molecule": "101", "E_ads": -2.0},
        ]
    ).to_csv(path, index=False)

    merged = _merge_preserving_existing_molecules(
        path,
        pd.DataFrame([{"molecule": "water", "E_ads": -3.0}]),
    )
    assert merged["molecule"].tolist() == ["NA", "101", "water"]
    assert all(isinstance(v, str) for v in merged["molecule"].tolist())

    # Updating "101" replaces only "101" while keeping "NA".
    merged.to_csv(path, index=False)
    updated = _merge_preserving_existing_molecules(
        path,
        pd.DataFrame([{"molecule": "101", "E_ads": -9.5}]),
    )
    assert set(updated["molecule"].tolist()) == {"NA", "101", "water"}
    assert updated.loc[updated["molecule"] == "101", "E_ads"].tolist() == [-9.5]

    # Mixed single + multi-molecule table: single-molecule "water" merge must NOT
    # delete multi-molecule rows whose "molecule" column is also "water".
    details_path = tmp_path / "saturation_details.csv"
    pd.DataFrame(
        [
            {"molecules": "water_CO2", "molecule": "water", "E_ads": -0.8},
            {"molecules": "", "molecule": "water", "E_ads": -0.5},
        ]
    ).to_csv(details_path, index=False)

    mixed = _merge_preserving_existing_molecules(
        details_path,
        pd.DataFrame([{"molecule": "water", "E_ads": -1.2}]),
        key_col="molecule",
    )
    assert len(mixed) == 2
    multi_rows = mixed[mixed["molecules"] == "water_CO2"]
    assert len(multi_rows) == 1
    assert multi_rows["E_ads"].tolist() == [-0.8]
    single_rows = mixed[mixed["molecules"].isna()]
    assert len(single_rows) == 1
    assert single_rows["E_ads"].tolist() == [-1.2]


def test_ntuplet_detail_rows_populate_row0_from_committed_unit_and_dedup_atoms(
    tmp_path,
    monkeypatch,
):
    """n-tuplet row 0 uses committed_units[0] (not composite best_result) and aggregates metadata."""
    from metalsurfer.io_results import _read_csv_or_none, save_saturation_results
    from metalsurfer.models import (
        MultiMolSaturationRunResult,
        MultiMolSaturationStepResult,
        SaturationRunResult,
        SaturationStepResult,
    )
    from metalsurfer.reporting import (
        PlacementFailure,
        format_failure_summary_text,
        format_results_saved_line,
    )

    monkeypatch.chdir(tmp_path)
    slab = make_slab()
    shared_composite = place_molecule_on_slab(slab, make_water())

    composite_best = make_screening_result(
        molecule="composite_placeholder",
        placement_id=99,
        energy_adsorption=-2.4,
        atoms=shared_composite,
        slab_size=len(slab),
        distance=1.11,
    )
    unit0 = make_screening_result(
        molecule="NA",
        placement_id=4,
        energy_adsorption=-1.1,
        atoms=shared_composite,
        slab_size=len(slab),
        distance=2.45,
    )
    unit1 = make_screening_result(
        molecule="101",
        placement_id=7,
        energy_adsorption=-1.3,
        atoms=shared_composite,
        slab_size=len(slab),
        distance=2.85,
    )
    mm_step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="NA",
        n_molecules_on_slab=2,
        best_result=composite_best,
        per_molecule_results={"NA": [unit0, unit1]},
        per_molecule_budgets={"NA": 4, "101": 4},
        n_added=2,
        committed_results=[unit0, unit1],
    )
    mm_run = MultiMolSaturationRunResult(
        molecules=["NA", "101"],
        steps=[mm_step],
        n_molecules_at_saturation=2,
        final_slab_atoms=shared_composite,
        molecule_counts={"NA": 1, "101": 1},
    )

    single_res = make_screening_result(
        molecule="NA",
        placement_id=0,
        energy_adsorption=-0.9,
        atoms=shared_composite.copy(),
        slab_size=len(slab),
        distance=2.2,
    )
    single_run = SaturationRunResult(
        molecule="NA",
        steps=[
            SaturationStepResult(
                step=1,
                molecule="NA",
                n_molecules_on_slab=1,
                best_result=single_res,
                all_results=[single_res],
            )
        ],
        n_molecules_at_saturation=1,
        final_slab_atoms=shared_composite.copy(),
    )

    save_saturation_results(
        [mm_run, single_run],
        surface_type="tuplet_row0",
        config=AdsorptionConfig(),
        material_type="slab",
    )

    out_dir = tmp_path / "results_tuplet_row0"
    details = _read_csv_or_none(out_dir / "saturation_details.csv")
    assert details is not None
    assert len(details) == 3

    from metalsurfer.models import saturation_molecule_label

    mm_label = saturation_molecule_label(["NA", "101"])
    summary = _read_csv_or_none(out_dir / "saturation_summary.csv")
    assert summary is not None
    mm_summary = summary[summary["molecules"] == mm_label]
    assert len(mm_summary) == 1
    assert json.loads(mm_summary["molecule_counts"].iloc[0]) == {"101": 1, "NA": 1}
    mm_rows = details[details["molecules"] == mm_label].reset_index(drop=True)
    assert len(mm_rows) == 2
    assert mm_rows["committed_molecule"].tolist() == ["NA", "101"]
    assert mm_rows["placement_id"].tolist() == [4, 7]
    assert mm_rows["distance"].tolist() == pytest.approx([2.45, 2.85])
    assert mm_rows["energy_adsorption"].tolist() == pytest.approx([-1.1, -1.3])

    # Both placements sharing id(shared_composite) exist and share the same hard-linked inode.
    p4 = (
        out_dir
        / f"xyz_structures/{mm_label}_saturation/step_001_placements/NA/conformer_004.xyz"
    )
    p7 = (
        out_dir
        / f"xyz_structures/{mm_label}_saturation/step_001_placements/NA/conformer_007.xyz"
    )
    assert p4.exists() and p7.exists()
    assert p4.stat().st_ino == p7.stat().st_ino

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["n_molecules"] == 2
    assert meta["n_saturation_runs"] == 2
    assert meta["total_steps"] == 2
    assert meta["n_molecules_at_saturation"] == 3

    # Verify reporting formatting fixes.
    assert (
        format_results_saved_line(results_dir="results_tuplet_row0")
        == "Results saved to results_tuplet_row0/ (XYZ, CSV)"
    )
    failure_text = format_failure_summary_text(
        PlacementFailure(
            n_placements_attempted=4,
            n_initial_placements=0,
            generation_failures={"zeta": 2, "alpha": 2, "top": 3},
        )
    )
    assert "    top: 3\n    alpha: 2\n    zeta: 2" in failure_text


def test_vasp_incar_system_sanitization_and_invalid_cell_guards(tmp_path):
    """_write_vasp_inputs strips INCAR injection chars and skips degenerate/left-handed cells."""
    import numpy as np

    from metalsurfer.io_results import _write_vasp_inputs

    slab = _tiny_cu_slab()
    vasp_dir = tmp_path / "vasp_safe"
    _write_vasp_inputs(
        slab,
        str(vasp_dir),
        "water\nNSW = 9999; LWAVE = .TRUE. # comment ! bang",
        system_name="Cu111\r\nISIF = 3",
        config=AdsorptionConfig(write_vasp_inputs=True),
    )
    incar_lines = (vasp_dir / "INCAR").read_text(encoding="utf-8").splitlines()
    system_lines = [line for line in incar_lines if line.startswith("SYSTEM = ")]
    assert len(system_lines) == 1
    assert all(ch not in system_lines[0] for ch in ("\r", "\n", ";", "#", "!"))
    assert "NSW = 9999" in system_lines[0]
    assert all(
        tok not in line
        for line in incar_lines[1:]
        for tok in ("NSW = 9999", "ISIF = 3", "LWAVE = .TRUE.")
    )

    # Zero-volume cell is skipped cleanly.
    zero_dir = tmp_path / "vasp_zero"
    _write_vasp_inputs(
        Atoms("Cu", positions=[[0.0, 0.0, 0.0]]),
        str(zero_dir),
        "Cu",
        config=AdsorptionConfig(write_vasp_inputs=True),
    )
    assert not (zero_dir / "POSCAR").exists()

    # Left-handed cell (det < 0) is skipped cleanly.
    lh = slab.copy()
    lh.set_cell(np.diag([5.0, 5.0, -10.0]))
    lh_dir = tmp_path / "vasp_lh"
    _write_vasp_inputs(
        lh,
        str(lh_dir),
        "Cu",
        config=AdsorptionConfig(write_vasp_inputs=True),
    )
    assert not (lh_dir / "POSCAR").exists()


def test_public_io_and_reporting_entrypoints(workdir):
    """Exercise setup_directories, write_run_settings, and reporting helpers."""
    from ase.calculators.emt import EMT

    from metalsurfer.io_results import (
        _clean_atoms_for_xyz,
        _timing_extra_fields,
        setup_directories,
        write_run_settings,
    )
    from metalsurfer.reporting import (
        BO_FAILURE_PENALTY_STAGES,
        ConformerFailure,
        format_failures_by_molecule,
        format_saturation_completion,
    )

    cfg = AdsorptionConfig()
    setup_directories(["pub_test"], write_vasp_inputs=False)
    assert (workdir / "results_pub_test/xyz_structures").is_dir()

    with_calc = _tiny_cu_slab()
    with_calc.calc = EMT()
    assert _clean_atoms_for_xyz(with_calc).calc is None

    write_run_settings(
        "pub_test",
        cfg,
        **_timing_extra_fields(
            smiles_file="molecules.smi",
            n_molecules=1,
            total_configs=1,
            t_ref_s=0.1,
            t_total_s=0.5,
        ),
    )
    meta = json.loads((workdir / "results_pub_test/run_metadata.json").read_text())
    assert meta["input"]["n_molecules"] == 1
    assert meta["input"]["smiles_file"] == "molecules.smi"
    assert meta["results"]["total_configurations"] == 1

    assert "filter" in BO_FAILURE_PENALTY_STAGES
    msg = format_failures_by_molecule({"water": ConformerFailure(reason="bad smiles")})
    assert "Failures for water:" in msg
    comp = format_saturation_completion(
        label="Water",
        n_molecules_at_saturation=1,
        n_steps=1,
        results_dir="results_pub_test",
    )
    assert "Results saved to results_pub_test/ (XYZ, CSV)" in comp


def test_io_results_empty_csv_and_non_dict_metadata_recover(tmp_path):
    from metalsurfer.io_results import _read_csv_or_none

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert _read_csv_or_none(empty_csv) is None

    meta_path = tmp_path / "run_metadata.json"
    meta_path.write_text("[1, 2, 3]", encoding="utf-8")
    written = _write_run_metadata_file(tmp_path, {"surface_type": "slab"})
    assert written == meta_path
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {"surface_type": "slab"}


def test_io_results_samefile_link_nondeepcopy_filter_and_batched_multis(
    tmp_path, monkeypatch
):
    """_link_or_copy_replace handles samefile, write_run_settings skips callables before deepcopy."""
    import json
    import threading

    from metalsurfer.io_results import (
        _link_or_copy_replace,
        _read_csv_or_none,
        save_saturation_results,
        write_run_settings,
    )

    from .factories import make_multi_mol_saturation_run, make_saturation_run

    src = tmp_path / "same.xyz"
    src.write_text("hello", encoding="utf-8")
    _link_or_copy_replace(src, src)
    assert list(tmp_path.iterdir()) == [src]

    lock = threading.Lock()

    class _NoCopyFilter:
        def __call__(self, spec):
            return lock is not None and spec is not None

        def __deepcopy__(self, _memo):
            raise TypeError("cannot deepcopy lock")

    monkeypatch.chdir(tmp_path)
    cfg = AdsorptionConfig(placement_filter=_NoCopyFilter())
    write_run_settings("slab", cfg)
    meta = json.loads((tmp_path / "results_slab" / "run_metadata.json").read_text())
    assert "placement_filter" not in meta["config"]
    r1 = make_multi_mol_saturation_run(molecules=["water", "co"])
    r2 = make_multi_mol_saturation_run(molecules=["h2", "o2"])
    s1 = make_saturation_run(molecule="water")
    s2 = make_saturation_run(molecule="co")
    save_saturation_results(
        [r1, r2, s1, s2],
        surface_type="batch_sat",
        config=AdsorptionConfig(),
        material_type="slab",
    )
    summary_df = _read_csv_or_none(
        tmp_path / "results_batch_sat/saturation_summary.csv"
    )
    assert summary_df is not None
    assert set(summary_df["molecules"].dropna()) == {"co_water", "h2_o2"}
    assert set(summary_df["molecule"].dropna()) == {"water", "co"}


def test_save_saturation_write_settings_false_and_zero_step_prunes_stale_rows(
    tmp_path, monkeypatch
):
    from metalsurfer.io_results import _read_csv_or_none, save_saturation_results
    from metalsurfer.models import SaturationRunResult

    from .factories import make_saturation_run

    monkeypatch.chdir(tmp_path)
    run_water = make_saturation_run(molecule="water")
    run_co = make_saturation_run(molecule="co")
    cfg = AdsorptionConfig()
    save_saturation_results(
        [run_water, run_co],
        surface_type="prune_sat",
        config=cfg,
        material_type="slab",
        write_settings=False,
    )
    res_dir = tmp_path / "results_prune_sat"
    assert not (res_dir / "run_metadata.json").exists()
    details_before = _read_csv_or_none(res_dir / "saturation_details.csv")
    assert details_before is not None
    assert set(details_before["molecule"]) == {"water", "co"}

    zero_water = SaturationRunResult(
        molecule="water",
        steps=[],
        n_molecules_at_saturation=0,
        final_slab_atoms=run_water.final_slab_atoms,
    )
    save_saturation_results(
        [zero_water],
        surface_type="prune_sat",
        config=cfg,
        material_type="slab",
        write_settings=False,
    )
    details_after = _read_csv_or_none(res_dir / "saturation_details.csv")
    assert details_after is not None
    assert set(details_after["molecule"]) == {"co"}
    summary_after = _read_csv_or_none(res_dir / "saturation_summary.csv")
    assert summary_after is not None
    row_water = summary_after[summary_after["molecule"] == "water"].iloc[0]
    assert int(row_water["n_steps"]) == 0

    # Rerun with save_all=False must prune stale Run-1 rows from saturation_placements_detailed.csv.
    save_saturation_results(
        [run_water, run_co],
        surface_type="prune_save_all",
        config=AdsorptionConfig(saturation_save_all_placements=True),
        material_type="slab",
        write_settings=False,
    )
    det_path = tmp_path / "results_prune_save_all/saturation_placements_detailed.csv"
    assert set(_read_csv_or_none(det_path)["molecule"]) == {"water", "co"}
    save_saturation_results(
        [run_water],
        surface_type="prune_save_all",
        config=AdsorptionConfig(saturation_save_all_placements=False),
        material_type="slab",
        write_settings=False,
    )
    assert set(_read_csv_or_none(det_path)["molecule"]) == {"co"}


def test_atomic_replace_write_respects_process_umask(tmp_path):
    import stat

    from metalsurfer.io_results import _atomic_replace_write

    old_umask = os.umask(0o022)
    try:
        public = tmp_path / "public.txt"
        _atomic_replace_write(public, lambda p: p.write_text("ok", encoding="utf-8"))
        assert stat.S_IMODE(public.stat().st_mode) == 0o644

        public.chmod(0o640)
        _atomic_replace_write(public, lambda p: p.write_text("v2", encoding="utf-8"))
        assert stat.S_IMODE(public.stat().st_mode) == 0o640

        os.umask(0o077)
        secret = tmp_path / "secret.txt"
        _atomic_replace_write(secret, lambda p: p.write_text("ok", encoding="utf-8"))
        assert stat.S_IMODE(secret.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_save_molecule_results_empty_does_not_create_dirs(workdir):
    """save_molecule_results([], ...) must not create empty xyz_structures/vasp_inputs dirs."""
    save_molecule_results(
        "water",
        [],
        surface_type="empty_no_dirs",
        config=AdsorptionConfig(write_vasp_inputs=True),
    )
    assert not (workdir / "results_empty_no_dirs").exists()


class TestRunMetadata:
    def _write_timed(
        self,
        surface_type: str,
        config: AdsorptionConfig,
        *,
        smiles_file: str,
        n_molecules: int,
        total_configs: int,
        t_ref_s: float,
        t_total_s: float,
    ) -> None:
        from metalsurfer.io_results import _timing_extra_fields, write_run_settings

        write_run_settings(
            surface_type,
            config,
            **_timing_extra_fields(
                smiles_file=smiles_file,
                n_molecules=n_molecules,
                total_configs=total_configs,
                t_ref_s=t_ref_s,
                t_total_s=t_total_s,
            ),
        )

    def test_writes_valid_json(self, workdir):
        config = AdsorptionConfig(seed=123, placement_filter=lambda s: True)
        self._write_timed(
            surface_type="test",
            config=config,
            smiles_file="smiles.csv",
            n_molecules=10,
            total_configs=50,
            t_ref_s=2.0,
            t_total_s=20.0,
        )
        path = workdir / "results_test" / "run_metadata.json"
        assert path.exists()
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["surface_type"] == "test"
        assert meta["config"]["seed"] == 123
        assert "<function" not in json.dumps(meta["config"])
        assert meta["input"]["smiles_file"] == "smiles.csv"
        assert meta["input"]["n_molecules"] == 10
        assert meta["results"]["total_configurations"] == 50
        assert meta["timing"]["total_wall_clock_s"] == pytest.approx(20.0)
        assert meta["timing"]["molecules_per_second"] == pytest.approx(0.5)
        assert meta["timing"]["configs_per_second"] == pytest.approx(2.5)
        assert "timestamp" in meta

    def test_write_settings_and_metadata_merge(self, workdir):
        """Repeated write_run_settings calls merge top-level blocks and replace config atomically."""
        from metalsurfer.config import BOConfig
        from metalsurfer.io_results import write_run_settings

        config1 = AdsorptionConfig(
            seed=7,
            bo=BOConfig(failure_penalty_overrides={"generation": 18.0, "filter": 11.0}),
        )
        write_run_settings(
            surface_type="merge_test",
            config=config1,
            campaign="adsorption",
            n_molecules=2,
        )
        config2 = AdsorptionConfig(
            seed=9,
            bo=BOConfig(failure_penalty_overrides={"generation": 15.0}),
        )
        self._write_timed(
            surface_type="merge_test",
            config=config2,
            smiles_file="demo.csv",
            n_molecules=2,
            total_configs=8,
            t_ref_s=1.0,
            t_total_s=4.0,
        )
        meta = json.loads(
            (workdir / "results_merge_test" / "run_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta["campaign"] == "adsorption"
        assert meta["input"]["smiles_file"] == "demo.csv"
        assert meta["timing"]["total_wall_clock_s"] == pytest.approx(4.0)
        assert meta["config"]["seed"] == 9
        assert meta["config"]["bo"]["failure_penalty_overrides"] == {"generation": 15.0}


def test_default_new_file_mode_uses_proc_self_status_without_mutating_umask(
    monkeypatch,
):
    """On Linux, _default_new_file_mode reads /proc/self/status without calling os.umask."""
    import sys

    from metalsurfer import io_results as io_mod

    if sys.platform.startswith("linux") and os.path.isfile("/proc/self/status"):
        monkeypatch.setattr(
            io_mod.os,
            "umask",
            lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError(
                    "os.umask should not be called when /proc/self/status works"
                )
            ),
        )
        mode = io_mod._default_new_file_mode()
        assert 0 <= mode <= 0o666

    # Fallback path when /proc/self/status is unavailable.
    monkeypatch.undo()
    monkeypatch.setattr(io_mod, "_read_proc_self_umask", lambda: None)
    old_umask = os.umask(0o027)
    try:
        assert io_mod._default_new_file_mode() == (0o666 & ~0o027)
    finally:
        os.umask(old_umask)


def test_csv_preserves_numeric_context_hash_and_json_serializes_numpy(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from metalsurfer.io_results import _json_default, _read_csv_or_none

    p = tmp_path / "summary.csv"
    pd.DataFrame(
        [{"molecule": "NA", "context_hash": "00123456", "energy_adsorption": -1.0}]
    ).to_csv(p, index=False)
    df = _read_csv_or_none(p)
    assert df is not None
    assert df.loc[0, "context_hash"] == "00123456"
    assert df.loc[0, "molecule"] == "NA"
    dumped = json.loads(
        json.dumps(
            {"i": np.int64(3), "f": np.float32(1.5), "b": np.bool_(True)},
            default=_json_default,
        )
    )
    assert dumped == {"i": 3, "f": pytest.approx(1.5), "b": True}


def test_write_saturation_csv_bundle_warns_when_prune_key_column_missing(
    tmp_path, caplog
):
    """Prune path logs a warning when key column changed between single and multi runs."""
    from metalsurfer.result_paths import SATURATION_DETAILS_CSV

    details_path = tmp_path / SATURATION_DETAILS_CSV
    pd.DataFrame([{"molecule": "water", "step": 1}]).to_csv(details_path, index=False)

    with caplog.at_level(logging.WARNING, logger="metalsurfer.io_results"):
        caplog.clear()
        _merge_and_write_csv(
            details_path,
            [],
            key_col=None,
            prune_keys={"co_water"},
            prune_key_col="molecules",
        )
    assert "Cannot prune stale rows" in caplog.text
    assert "'molecules'" in caplog.text

    from metalsurfer.io_results import _concat_union_frames

    merged = _concat_union_frames(
        pd.DataFrame(columns=["molecule", "extra_empty"]),
        pd.DataFrame([{"molecule": "water"}]),
    )
    assert list(merged.columns) == ["molecule", "extra_empty"]
    assert len(merged) == 1


def test_run_metadata_config_round_trip_and_json_budgets(tmp_path, monkeypatch):
    """run_metadata.json round-trips via AdsorptionConfig.from_dict; budgets are JSON."""
    import json

    from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig
    from metalsurfer.io_results import write_run_settings
    from metalsurfer.models import MultiMolSaturationStepResult

    monkeypatch.chdir(tmp_path)
    cfg = AdsorptionConfig(
        num_placements=12,
        bo=BOConfig(
            initial_random=4,
            batch_size=2,
            transfer=BOTransferConfig(enabled=True, weight_cap=0.5),
        ),
        placement_filter=lambda _spec: True,
    )
    write_run_settings("test_rt", cfg)
    meta = json.loads((tmp_path / "results_test_rt" / "run_metadata.json").read_text())
    assert meta["placement_filter_set"] is True
    assert "placement_filter" not in meta["config"]
    restored = AdsorptionConfig.from_dict(json.loads(json.dumps(meta["config"])))
    assert restored.num_placements == 12
    assert restored.bo == cfg.bo

    step = MultiMolSaturationStepResult(
        step=1,
        winning_molecule="CO",
        n_molecules_on_slab=0,
        best_result=make_screening_result("CO", energy_adsorption=-0.5),
        per_molecule_results={},
        per_molecule_budgets={"H2O": 3, "CO": 5},
    )
    row = step.to_detail_row(results_dir="results_test", molecules_label="CO_H2O")
    assert json.loads(row["per_molecule_budgets"]) == {"CO": 5, "H2O": 3}

    with pytest.raises(ValueError, match="unknown keys"):
        AdsorptionConfig.from_dict({"not_a_real_field": 1})
    with pytest.raises(ValueError, match="must be a mapping"):
        AdsorptionConfig.from_dict(["bad"])  # type: ignore[arg-type]


def test_concat_union_frames_rejects_duplicate_columns():
    """_concat_union_frames raises ValueError on duplicate column labels."""
    from metalsurfer.io_results import _concat_union_frames

    dup_df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate column labels"):
        _concat_union_frames(dup_df)


def test_summary_csvs_record_context_hash_and_skip_existing_detects_conflict(workdir):
    """Summary CSVs carry schema_version/context_hash; skip_existing raises on settings conflict."""
    from metalsurfer.io_results import (
        save_saturation_results,
        save_summary_results,
    )
    from metalsurfer.ml.schema import ComputationContext
    from metalsurfer.models import ScreeningRunResult
    from metalsurfer.result_paths import ADSORPTION_ENERGY_SUMMARY_CSV
    from metalsurfer.workflow.shared import _select_molecules_for_processing

    cfg_a = AdsorptionConfig(seed=1, fmax=0.05)
    cfg_b = AdsorptionConfig(seed=2, fmax=0.05)
    expected_hash = ComputationContext.from_config(
        cfg_a, material_type="slab"
    ).settings_hash()

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-0.8)
    save_summary_results(
        [ScreeningRunResult.from_results("water", [sr])],
        surface_type="ctx_summary",
        config=cfg_a,
        material_type="slab",
    )
    sum_df = pd.read_csv(
        workdir / "results_ctx_summary" / ADSORPTION_ENERGY_SUMMARY_CSV,
        dtype=object,
    )
    assert sum_df.loc[0, "context_hash"] == expected_hash
    assert str(sum_df.loc[0, "schema_version"]) == "4.0"

    # Matching config skips water; conflicting config raises ValueError.
    mols, _, status = _select_molecules_for_processing(
        all_molecules=["water", "methane"],
        all_smiles=["O", "C"],
        skip_existing=True,
        is_saturation=False,
        results_dir=workdir / "results_ctx_summary",
        config=cfg_a,
        material_type="slab",
    )
    assert (mols, status) == (["methane"], "ok")

    with pytest.raises(ValueError, match="different settings.*context_hash"):
        _select_molecules_for_processing(
            all_molecules=["water", "methane"],
            all_smiles=["O", "C"],
            skip_existing=True,
            is_saturation=False,
            results_dir=workdir / "results_ctx_summary",
            config=cfg_b,
            material_type="slab",
        )

    # Saturation summary CSV also carries schema_version/context_hash and checks conflicts.
    save_saturation_results(
        [
            make_saturation_run(
                molecule="water",
                best_result=sr,
                final_slab_atoms=sr.atoms.copy(),
            )
        ],
        surface_type="ctx_sat",
        config=cfg_a,
        material_type="slab",
        write_settings=False,
    )
    sat_df = pd.read_csv(
        workdir / "results_ctx_sat" / SATURATION_SUMMARY_CSV, dtype=object
    )
    assert sat_df.loc[0, "context_hash"] == expected_hash
    assert str(sat_df.loc[0, "schema_version"]) == "4.0"

    with pytest.raises(ValueError, match="different settings.*context_hash"):
        _select_molecules_for_processing(
            all_molecules=["water"],
            all_smiles=["O"],
            skip_existing=True,
            is_saturation=True,
            results_dir=workdir / "results_ctx_sat",
            config=cfg_b,
            material_type="slab",
        )


def test_debug_site_overlays_molecule_label_and_saturation_vasp_system_name(workdir):
    """_write_debug_site_overlays supports molecule_label; save_saturation_results forwards system_name."""
    import numpy as np

    from metalsurfer.io_results import (
        _write_debug_site_overlays,
        save_saturation_results,
    )

    slab = make_slab()
    xyz_dir = workdir / "overlay_test"
    _write_debug_site_overlays(
        slab,
        plugin_xyz=np.array([[0.0, 0.0, 5.0]]),
        final_xyz=np.array([[1.0, 1.0, 5.0]]),
        xyz_dir=xyz_dir,
        step=1,
        molecule_label="water",
    )
    assert (xyz_dir / "sites_plugin_water_step001.xyz").exists()
    assert (xyz_dir / "sites_final_water_step001.xyz").exists()
    with pytest.raises(ValueError, match="molecule_label"):
        _write_debug_site_overlays(
            slab,
            plugin_xyz=np.empty((0, 3)),
            final_xyz=np.empty((0, 3)),
            xyz_dir=xyz_dir,
            step=1,
            molecule_label="../escape",
        )

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-0.9)
    save_saturation_results(
        [
            make_saturation_run(
                molecule="water",
                best_result=sr,
                final_slab_atoms=sr.atoms.copy(),
            )
        ],
        surface_type="sat_vasp_sysname",
        config=AdsorptionConfig(write_vasp_inputs=True),
        material_type="slab",
        write_settings=False,
        system_name="Cu111_demo",
    )
    incar = (
        workdir
        / "results_sat_vasp_sysname"
        / "vasp_inputs"
        / "water_saturation"
        / "step_001"
        / "INCAR"
    ).read_text(encoding="utf-8")
    assert "SYSTEM = water on Cu111_demo" in incar


def test_skip_existing_accepts_cuda_device_alias_and_rejects_mismatch(workdir):
    """Resume matches bare 'cuda' against 'cuda:0' alias while still rejecting real mismatches."""
    from metalsurfer.io_results import save_summary_results
    from metalsurfer.models import ScreeningRunResult
    from metalsurfer.workflow import shared as shared_mod

    cfg_cuda0 = AdsorptionConfig(seed=1, fmax=0.05, device="cuda:0")
    cfg_cuda = AdsorptionConfig(seed=1, fmax=0.05, device="cuda")
    cfg_cpu = AdsorptionConfig(seed=1, fmax=0.05, device="cpu")
    cfg_fmax = AdsorptionConfig(seed=1, fmax=0.04, device="cuda")

    sr = make_screening_result(molecule="water", placement_id=0, energy_adsorption=-0.8)
    save_summary_results(
        [ScreeningRunResult.from_results("water", [sr])],
        surface_type="cuda_alias_resume",
        config=cfg_cuda0,
        material_type="slab",
    )
    results_dir = workdir / "results_cuda_alias_resume"

    mols, _, status = shared_mod._select_molecules_for_processing(
        all_molecules=["water", "methane"],
        all_smiles=["O", "C"],
        skip_existing=True,
        is_saturation=False,
        results_dir=results_dir,
        config=cfg_cuda,
        material_type="slab",
    )
    assert (mols, status) == (["methane"], "ok")

    for bad_cfg in (cfg_cpu, cfg_fmax):
        with pytest.raises(ValueError, match="different settings.*context_hash"):
            shared_mod._select_molecules_for_processing(
                all_molecules=["water", "methane"],
                all_smiles=["O", "C"],
                skip_existing=True,
                is_saturation=False,
                results_dir=results_dir,
                config=bad_cfg,
                material_type="slab",
            )


def test_results_dir_lock_fallback_and_refcount_cleanup(tmp_path, monkeypatch, caplog):
    """_results_dir_lock locks with fcntl, degrades on ENOSYS/None, re-raises unexpected errors, and cleans _DIR_LOCKS."""
    import metalsurfer._logging as log_mod
    import metalsurfer.io_results as io_mod

    io_mod._DIR_LOCKS.clear()
    with io_mod._results_dir_lock(tmp_path):
        assert (tmp_path / ".metalsurfer.lock").exists()
        assert tmp_path.resolve() in io_mod._DIR_LOCKS
    assert io_mod._DIR_LOCKS == {}

    if io_mod.fcntl is not None:
        warn_key = f"flock_unsupported:{errno.ENOSYS}"
        log_mod._warned_once.discard(warn_key)

        def _enosys(_fd, _op):
            raise OSError(errno.ENOSYS, "not supported")

        monkeypatch.setattr(io_mod.fcntl, "flock", _enosys)
        with (
            caplog.at_level(logging.WARNING, logger=io_mod.__name__),
            io_mod._results_dir_lock(tmp_path),
        ):
            assert tmp_path.resolve() in io_mod._DIR_LOCKS
        assert any("flock" in rec.message for rec in caplog.records)
        assert io_mod._DIR_LOCKS == {}

        for err_code in (errno.EIO, errno.EPERM, errno.EINVAL):

            def _fail(_fd, _op, _code=err_code):
                raise OSError(_code, "lock failure")

            monkeypatch.setattr(io_mod.fcntl, "flock", _fail)
            with pytest.raises(OSError) as exc_info, io_mod._results_dir_lock(tmp_path):
                pass
            assert exc_info.value.errno == err_code
            assert io_mod._DIR_LOCKS == {}

    monkeypatch.setattr(io_mod, "fcntl", None)
    sub = tmp_path / "no_fcntl"
    with io_mod._results_dir_lock(sub):
        assert sub.is_dir()
    assert io_mod._DIR_LOCKS == {}


def test_merge_and_write_csv_prune_nonexistent_does_not_create_dir_or_lock(tmp_path):
    """Pruning a nonexistent CSV path exits before creating the parent dir or lock file."""
    from metalsurfer.io_results import _merge_and_write_csv

    missing_dir = tmp_path / "never_created"
    missing_csv = missing_dir / "saturation_details.csv"
    _merge_and_write_csv(missing_csv, [], prune_keys={"water"})
    assert not missing_dir.exists()
    assert not (missing_dir / ".metalsurfer.lock").exists()


def test_write_saturation_step_xyz_preserves_non_generated_eads_files(tmp_path):
    """Stale cleanup unlinks only generated step_NNN_Eads_<float|nan|inf>.xyz files."""
    slab = _tiny_cu_slab()
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()

    old_generated = mol_dir / "step_001_Eads_-1.0000.xyz"
    old_generated.write_text("old generated\n", encoding="utf-8")
    old_nan = mol_dir / "step_001_Eads_nan.xyz"
    old_nan.write_text("old nan\n", encoding="utf-8")
    user_ref = mol_dir / "step_001_Eads_dft_ref.xyz"
    user_ref.write_text("user dft reference\n", encoding="utf-8")

    best = make_screening_result(
        atoms=slab, energy_adsorption=-1.25, slab_size=len(slab)
    )
    _write_saturation_step_xyz(best, str(mol_dir), step=1)

    assert (mol_dir / "step_001_Eads_-1.2500.xyz").exists()
    assert not old_generated.exists()
    assert not old_nan.exists()
    assert user_ref.exists()
    assert user_ref.read_text(encoding="utf-8") == "user dft reference\n"


def test_merge_run_metadata_resolved_configs_shallow_merge_and_clear(workdir):
    """resolved_configs always shallow-merges by molecule key and clears when set to None."""
    from metalsurfer.io_results import write_run_settings

    cfg = AdsorptionConfig(num_placements=None, seed=3)
    write_run_settings(
        surface_type="resolved_shallow_merge",
        config=cfg,
        resolved_configs={
            "water": {"num_placements": 8, "bo": {"initial_random": 4, "stale": 1}},
            "methane": {"num_placements": 12},
        },
    )
    # Shallow merge keeps methane and replaces water's dict wholesale (dropping "stale").
    write_run_settings(
        surface_type="resolved_shallow_merge",
        config=cfg,
        resolved_configs={
            "water": {"num_placements": 10, "bo": {"initial_random": 6}},
            "ethanol": {"num_placements": 14},
        },
    )
    meta_path = workdir / "results_resolved_shallow_merge" / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["resolved_configs"] == {
        "water": {"num_placements": 10, "bo": {"initial_random": 6}},
        "methane": {"num_placements": 12},
        "ethanol": {"num_placements": 14},
    }

    # resolved_configs=None deletes the key.
    write_run_settings(
        surface_type="resolved_shallow_merge",
        config=AdsorptionConfig(num_placements=5, seed=3),
        resolved_configs=None,
    )
    meta_cleared = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "resolved_configs" not in meta_cleared


def _run_result(molecule: str, results: list) -> ScreeningRunResult:
    return ScreeningRunResult(
        molecule=molecule,
        results=results,
        summary=build_molecule_summary(molecule, results),
    )


class TestSaveSummaryResults:
    def test_writes_detailed_and_summary_csv(self, workdir):
        results = [
            make_screening_result(
                molecule="water", placement_id=0, energy_adsorption=-1.5
            ),
            make_screening_result(
                molecule="water", placement_id=1, energy_adsorption=-2.0
            ),
        ]
        rr = _run_result("water", results)
        save_summary_results(
            [rr],
            surface_type="test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        detailed = workdir / "results_test" / "adsorption_energies_detailed.csv"
        summary_path = workdir / "results_test" / "adsorption_energy_summary.csv"
        assert detailed.exists() and summary_path.exists()
        df = pd.read_csv(summary_path)
        assert list(df["molecule"]) == ["water"]
        detail_df = pd.read_csv(detailed)
        assert (
            "xyz_path" in detail_df.columns and "poscar_path" not in detail_df.columns
        )
        assert "conformer_000.xyz" in detail_df.iloc[0]["xyz_path"]

    def test_empty_results_no_crash(self, workdir):
        cfg = AdsorptionConfig()
        save_summary_results([], surface_type="empty", config=cfg, material_type="slab")
        assert not (
            workdir / "results_empty" / "adsorption_energies_detailed.csv"
        ).exists()

    def test_detailed_csv_includes_placement_descriptor_columns(self, workdir):
        """Lean detailed CSV keeps pose features; provenance needs the knob."""
        descriptor = make_placement_descriptor(
            orientation_type="vertical",
            x=1.0,
            y=2.0,
            shape="linear",
        )
        results = [
            make_screening_result(
                energy_adsorption=-1.5,
                placement_descriptor=descriptor,
            ),
        ]
        rr = _run_result("water", results)
        save_summary_results(
            [rr],
            surface_type="test",
            config=AdsorptionConfig(),
            material_type="slab",
        )
        detail_df = pd.read_csv(
            workdir / "results_test" / "adsorption_energies_detailed.csv"
        )
        assert "conformer_index" in detail_df.columns
        assert "x_abs" in detail_df.columns
        assert "quat_w" in detail_df.columns
        assert "orientation_type" not in detail_df.columns
        assert "site_type" not in detail_df.columns
        assert "shape" not in detail_df.columns
        assert "initial_orientation_type" not in detail_df.columns

        save_summary_results(
            [rr],
            surface_type="test_rich",
            config=AdsorptionConfig(export_placement_provenance=True),
            material_type="slab",
        )
        rich_df = pd.read_csv(
            workdir / "results_test_rich" / "adsorption_energies_detailed.csv"
        )
        assert "initial_orientation_type" in rich_df.columns
        assert "initial_site_type" in rich_df.columns
        assert "initial_shape" in rich_df.columns
        assert rich_df.iloc[0]["initial_orientation_type"] == "vertical"
        assert rich_df.iloc[0]["initial_shape"] == "linear"

    def test_prune_keys_removes_stale_rows_even_when_run_results_empty(self, workdir):
        cfg = AdsorptionConfig()
        r_water = [make_screening_result(molecule="water", energy_adsorption=-1.5)]
        r_other = [make_screening_result(molecule="other", energy_adsorption=-1.0)]
        save_summary_results(
            [_run_result("water", r_water), _run_result("other", r_other)],
            surface_type="prune_empty",
            config=cfg,
            material_type="slab",
        )
        save_summary_results(
            [],
            surface_type="prune_empty",
            config=cfg,
            material_type="slab",
            prune_keys=["water"],
        )
        base = workdir / "results_prune_empty"
        assert list(
            pd.read_csv(base / "adsorption_energies_detailed.csv")["molecule"]
        ) == ["other"]
        assert list(
            pd.read_csv(base / "adsorption_energy_summary.csv")["molecule"]
        ) == ["other"]


class TestSaveMoleculeResults:
    @pytest.mark.parametrize(
        ("surface_type", "write_vasp"),
        [("test", False), ("vasp_test", True)],
    )
    def test_writes_xyz_and_optional_vasp(self, workdir, surface_type, write_vasp):
        entry = make_screening_result(energy_adsorption=-1.5)
        save_molecule_results(
            "water",
            [entry],
            surface_type=surface_type,
            config=AdsorptionConfig(write_vasp_inputs=write_vasp),
        )
        base = workdir / f"results_{surface_type}"
        assert (base / "xyz_structures/water_all/conformer_000.xyz").exists()
        vasp_dir = base / "vasp_inputs/water_all/conformer_000"
        if write_vasp:
            assert (vasp_dir / "POSCAR").exists()
            assert (vasp_dir / "INCAR").exists()
            assert (vasp_dir / "KPOINTS").exists()
        else:
            assert not vasp_dir.exists()

    def test_campaign_two_molecules_combined_csv(self, workdir):
        water_results = [make_screening_result(energy_adsorption=-1.5)]
        other_results = [
            make_screening_result(
                molecule="other", energy_adsorption=-1.0, distance=2.6
            )
        ]
        st = "campaign_test"
        config = AdsorptionConfig()
        save_molecule_results("water", water_results, surface_type=st, config=config)
        save_molecule_results("other", other_results, surface_type=st, config=config)
        combined = [
            _run_result("water", water_results),
            _run_result("other", other_results),
        ]
        save_summary_results(
            combined, surface_type=st, config=config, material_type="slab"
        )
        base = workdir / f"results_{st}"
        assert (base / "xyz_structures/water_all/conformer_000.xyz").exists()
        assert (base / "xyz_structures/other_all/conformer_000.xyz").exists()
        df = pd.read_csv(base / "adsorption_energies_detailed.csv")
        sdf = pd.read_csv(base / "adsorption_energy_summary.csv")
        assert set(df["molecule"].unique()) == {"water", "other"}
        assert len(sdf) == 2
        assert set(sdf["molecule"]) == {"water", "other"}


def test_merge_and_write_csv_empty_prune_preserves_untouched_rows_byte_for_byte(
    tmp_path,
):
    """rows=[] prune filters via stdlib csv without pandas NA or numeric coercion."""
    csv_path = tmp_path / "detailed.csv"
    header = "molecule,xyz_path,bo_transfer_disabled_reason,initial_site_type,score\n"
    kept_row = "keep_mol,NA,None,N/A,00123\n"
    pruned_row = "drop_mol,foo.xyz,null,atop,1.500\n"
    csv_path.write_text(header + kept_row + pruned_row, encoding="utf-8")

    _merge_and_write_csv(csv_path, [], key_col="molecule", prune_keys={"drop_mol"})

    assert csv_path.read_text(encoding="utf-8") == header + kept_row


def test_run_metadata_rejects_nan_and_non_json_types(tmp_path):
    """_write_run_metadata_file enforces strict JSON (no NaN, no silent str() coercion)."""
    # PathLike is serialized cleanly.
    meta_path = _write_run_metadata_file(
        tmp_path,
        {"path": Path("/tmp/demo"), "n": np.int64(4)},
    )
    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert loaded == {"path": "/tmp/demo", "n": 4}

    for bad_val in (float("nan"), np.float64("nan"), float("inf")):
        with pytest.raises(ValueError):
            _write_run_metadata_file(tmp_path, {"bad": bad_val})

    for bad_obj in ({1, 2}, np.array([1, 2]), object()):
        with pytest.raises(TypeError, match="not JSON serializable"):
            _write_run_metadata_file(tmp_path, {"bad": bad_obj})


def test_stale_conformer_and_saturation_artifact_pruning_preserves_user_files(workdir):
    """Stale generated conformer/step files are pruned while user files and OUTCAR survive."""
    slab = _tiny_cu_slab()
    st_mol = "prune_mol_artifacts"
    cfg_vasp = AdsorptionConfig(write_vasp_inputs=True)
    save_molecule_results(
        "water",
        [
            make_screening_result(atoms=slab, placement_id=i, slab_size=len(slab))
            for i in range(3)
        ],
        surface_type=st_mol,
        config=cfg_vasp,
    )
    base = workdir / f"results_{st_mol}"
    # Add user files: a custom xyz and an OUTCAR inside stale conformer_002 VASP dir.
    (base / "xyz_structures/water_all/user_ref.xyz").write_text(
        "user xyz\n", encoding="utf-8"
    )
    (base / "vasp_inputs/water_all/conformer_002/OUTCAR").write_text(
        "dft output\n", encoding="utf-8"
    )

    # Resave with only placement_id=0.
    save_molecule_results(
        "water",
        [make_screening_result(atoms=slab, placement_id=0, slab_size=len(slab))],
        surface_type=st_mol,
        config=cfg_vasp,
    )
    assert_paths_exist(
        base,
        [
            "xyz_structures/water_all/conformer_000.xyz",
            "xyz_structures/water_all/user_ref.xyz",
            "vasp_inputs/water_all/conformer_002/OUTCAR",
        ],
    )
    # conformer_001 VASP dir had only generated files -> removed; conformer_002 keeps OUTCAR.
    for pruned in (
        "xyz_structures/water_all/conformer_001.xyz",
        "xyz_structures/water_all/conformer_002.xyz",
        "xyz_structures/water_adsorbate_only/conformer_001_adsorbate.xyz",
        "vasp_inputs/water_all/conformer_001",
        "vasp_inputs/water_all/conformer_002/POSCAR",
        "vasp_inputs/water_all/conformer_002/INCAR",
        "vasp_inputs/water_all/conformer_002/KPOINTS",
    ):
        assert not (base / pruned).exists(), pruned

    # Saturation stale step & disabled placements pruning.
    st_sat = "prune_sat_artifacts"
    run_two_steps = make_saturation_run(
        molecule="water",
        steps=[
            SaturationStepResult(
                step=step,
                molecule="water",
                n_molecules_on_slab=step - 1,
                best_result=(
                    sr := make_screening_result(
                        atoms=slab,
                        placement_id=step - 1,
                        energy_adsorption=energy,
                        slab_size=len(slab),
                    )
                ),
                all_results=[sr],
            )
            for step, energy in ((1, -1.2), (2, -0.9))
        ],
    )
    save_saturation_results(
        [run_two_steps],
        surface_type=st_sat,
        config=AdsorptionConfig(
            write_vasp_inputs=True, saturation_save_all_placements=True
        ),
        material_type="slab",
        write_settings=False,
    )
    sat_base = workdir / f"results_{st_sat}"
    (sat_base / "xyz_structures/water_saturation/step_002_Eads_dft_ref.xyz").write_text(
        "dft ref\n", encoding="utf-8"
    )
    (sat_base / "vasp_inputs/water_saturation/step_002/OUTCAR").write_text(
        "step2 outcar\n", encoding="utf-8"
    )

    # Resave with only step 1 and saturation_save_all_placements=False.
    save_saturation_results(
        [make_saturation_run(molecule="water", steps=[run_two_steps.steps[0]])],
        surface_type=st_sat,
        config=AdsorptionConfig(
            write_vasp_inputs=True, saturation_save_all_placements=False
        ),
        material_type="slab",
        write_settings=False,
    )
    assert_paths_exist(
        sat_base,
        [
            "xyz_structures/water_saturation/step_001_best_slab.xyz",
            "xyz_structures/water_saturation/step_002_Eads_dft_ref.xyz",
            "vasp_inputs/water_saturation/step_002/OUTCAR",
        ],
    )
    for pruned in (
        "xyz_structures/water_saturation/step_002_best_slab.xyz",
        "xyz_structures/water_saturation/step_002_adsorbate.xyz",
        "xyz_structures/water_saturation/step_002_Eads_-0.9000.xyz",
        "xyz_structures/water_saturation/step_001_placements",
        "xyz_structures/water_saturation/step_002_placements",
        "vasp_inputs/water_saturation/step_002/POSCAR",
        "vasp_inputs/water_saturation/step_001_placements",
    ):
        assert not (sat_base / pruned).exists(), pruned
