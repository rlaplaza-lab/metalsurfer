"""Tests for the io_results merge helper and related result-writing behaviour."""

import errno
import json
import logging
import os
import warnings
from unittest.mock import patch

import pandas as pd
import pytest
from ase.build import fcc111
from ase.io import read

from metalsurfer.io_results import (
    _merge_preserving_existing_molecules,
    _write_clean_xyz,
    _write_run_metadata_file,
    _write_saturation_csv_bundle,
    _write_saturation_step_xyz,
    _write_site_overlay_xyz,
)
from metalsurfer.result_paths import SATURATION_SUMMARY_CSV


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

    _write_saturation_csv_bundle(
        str(results_dir),
        detail_rows=[],
        placement_rows=[],
        summary_rows=[],
        save_all=False,
    )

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

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
    n_slab = len(slab)
    markers = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=float)
    out = tmp_path / "sites.xyz"
    _write_site_overlay_xyz(slab, markers, out)

    read_back = read(str(out))
    assert len(read_back) == n_slab + 2
    numbers = read_back.get_atomic_numbers()
    assert np.all(numbers[n_slab:] == 0)
    np.testing.assert_allclose(read_back.get_positions()[n_slab:], markers)
    np.testing.assert_allclose(read_back.cell, slab.cell)


def test_write_debug_site_overlays_step_suffix(tmp_path):
    import numpy as np

    from metalsurfer.io_results import _write_debug_site_overlays

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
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

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
    out = tmp_path / "empty_sites.xyz"
    _write_site_overlay_xyz(slab, np.empty((0, 3), dtype=float), out)
    read_back = read(str(out))
    assert len(read_back) == len(slab)


def test_write_saturation_step_xyz_link_falls_back_on_exdev(tmp_path):
    from .conftest import make_screening_result

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
    best = make_screening_result(
        atoms=slab, energy_adsorption=-1.0, slab_size=len(slab)
    )
    mol_dir = tmp_path / "mol"
    mol_dir.mkdir()

    def _exdev_link(src, dst):
        raise OSError(errno.EXDEV, "cross-device")

    with patch("metalsurfer.io_results.os.link", side_effect=_exdev_link):
        _write_saturation_step_xyz(best, str(mol_dir), step=1)

    assert (mol_dir / "step_001_best_slab.xyz").exists()
    assert (mol_dir / "step_001_Eads_-1.0000.xyz").exists()


def test_write_saturation_step_xyz_replace_keeps_energy_path_visible(tmp_path):
    """Replacing an existing energy-tagged XYZ must not unlink before the new link."""
    from .conftest import make_screening_result

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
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
    from .conftest import make_screening_result

    slab = fcc111("Cu", size=(2, 2, 2), a=3.6, vacuum=5.0)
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
