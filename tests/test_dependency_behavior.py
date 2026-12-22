"""Tests for graceful behavior when optional dependencies are missing.

Uses ``unittest.mock.patch`` to simulate missing packages without
actually uninstalling them.  The restore ``importlib.reload()`` is
placed **after** the ``patch.dict`` context manager exits so that
``sys.modules`` is fully restored before the module is re-imported;
this prevents module-level sentinels (e.g. ``Chem = None`` in
``conformers.py``) from staying broken for subsequent tests.

Tests that reload the optimization module are skipped when torch is
installed, since optimization does a top-level import of torch and
patching is unreliable once torch is loaded.
"""

import builtins
import importlib
import sys
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import DependencyMissingError
from metalsurfer.surface_prep import create_slab_from_bulk
from tests.mlip_marks import torch_is_installed

# ``-m quick`` still imports this module. torch_is_installed skips the
# FairChem/CUDA probe unless this session can run these tests.
has_torch = torch_is_installed()

pytestmark = pytest.mark.dependency_behavior

_real_import = builtins.__import__


@contextmanager
def _reload_with_missing(module, missing: dict[str, object]):
    """Temporarily hide optional deps, reload module, then restore cleanly."""
    deps_submod = getattr(module, "_deps", None)
    try:
        with patch.dict(sys.modules, missing):
            if deps_submod is not None:
                importlib.reload(deps_submod)
            importlib.reload(module)
            yield module
    finally:
        if deps_submod is not None:
            importlib.reload(deps_submod)
        importlib.reload(module)


# ---------------------------------------------------------------------------
# RDKit missing — conformer generation
# ---------------------------------------------------------------------------


@contextmanager
def _reload_with_missing_rdkit(*modules):
    """Hide RDKit, reload shared accessor then consumers, then restore."""
    import metalsurfer._rdkit as rdkit_mod

    missing = {"rdkit": None, "rdkit.Chem": None, "rdkit.Chem.AllChem": None}
    try:
        with patch.dict(sys.modules, missing):
            importlib.reload(rdkit_mod)
            for module in modules:
                importlib.reload(module)
            yield
    finally:
        importlib.reload(rdkit_mod)
        for module in modules:
            importlib.reload(module)


class TestMissingRDKit:
    def test_conformer_generation_raises_clear_error(self):
        """create_conformers_from_smiles must raise DependencyMissingError with install hint."""
        import metalsurfer.conformers as mod

        with (
            _reload_with_missing_rdkit(mod),
            pytest.raises(DependencyMissingError, match="rdkit"),
        ):
            mod.create_conformers_from_smiles(
                "O", config=AdsorptionConfig(num_conformers=1)
            )

    def test_filter_helpers_degrade_gracefully(self):
        """RDKit-dependent filter helpers should return None, not crash."""
        import metalsurfer.filters as fmod

        with _reload_with_missing_rdkit(fmod):
            assert fmod._mol_from_smiles("O") is None

    def test_check_decomposition_raises_when_rdkit_missing(self):
        """check_decomposition must raise DependencyMissingError when RDKit missing and reference_smiles provided."""
        import metalsurfer.filters as fmod

        with _reload_with_missing_rdkit(fmod):
            from ase import Atoms

            atoms = Atoms("OH2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            with pytest.raises(DependencyMissingError, match="rdkit"):
                fmod.check_decomposition(
                    atoms,
                    reference_smiles="O",
                    surface_symbols=None,
                    connectivity_multiplier=1.3,
                    material_type="nanoparticle",
                )

    def test_is_flat_aromatic_with_en_raises_when_rdkit_missing(self):
        """_is_flat_aromatic_with_en must raise DependencyMissingError when RDKit missing."""
        import metalsurfer.placement.orientation as omod

        with (
            _reload_with_missing_rdkit(omod),
            pytest.raises(DependencyMissingError, match="rdkit"),
        ):
            omod._is_flat_aromatic_with_en("c1ccccc1O")


# ---------------------------------------------------------------------------
# torch-sim missing — batched optimisation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    has_torch,
    reason="torch installed (covered in CI job without torch); patching unreliable when present",
)
class TestMissingTorchSim:
    def test_optimize_isolated_raises_clear_error(self):
        """optimize_isolated_molecules_batched must raise DependencyMissingError."""
        import metalsurfer.optimization as omod

        with _reload_with_missing(
            omod,
            {
                "torch_sim": None,
                "torch_sim.autobatching": None,
                "torch_sim.constraints": None,
            },
        ):
            from ase import Atoms

            water = Atoms("OH2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            with pytest.raises(DependencyMissingError, match="torch-sim"):
                omod.optimize_isolated_molecules_batched(
                    [water],
                    ts_model=MagicMock(),
                    config=AdsorptionConfig(),
                )

    def test_optimize_slab_raises_clear_error(self):
        """optimize_adsorbate_slab_batched must raise DependencyMissingError."""
        import metalsurfer.optimization as omod

        with _reload_with_missing(
            omod,
            {
                "torch_sim": None,
                "torch_sim.autobatching": None,
                "torch_sim.constraints": None,
            },
        ):
            from ase import Atoms

            slab = Atoms("Ru4", positions=[[i, 0, 0] for i in range(4)])
            slab.set_cell([10, 10, 10])
            slab.set_pbc(True)
            combined = slab.copy()
            with pytest.raises(DependencyMissingError, match="torch-sim"):
                omod.optimize_adsorbate_slab_batched(
                    [combined],
                    slab,
                    ts_model=MagicMock(),
                    config=AdsorptionConfig(),
                )

    def test_capacity_estimation_falls_back_when_unavailable(self):
        """estimate_parallel_relaxation_capacity degrades to capacity=1 without torch_sim."""
        import metalsurfer.optimization as omod

        with _reload_with_missing(
            omod,
            {
                "torch_sim": None,
                "torch_sim.autobatching": None,
                "torch_sim.constraints": None,
            },
        ):
            from ase import Atoms

            rep = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[10, 10, 20], pbc=True)
            cap = omod.estimate_parallel_relaxation_capacity(
                None,
                rep,
                AdsorptionConfig(),
                frozen_indices=[],
            )
            assert cap.n_systems == 1
            assert cap.max_memory_scaler is None


# ---------------------------------------------------------------------------
# create_slab_from_bulk — import errors
# ---------------------------------------------------------------------------


class TestCreateSlabFromBulkImportErrors:
    """``create_slab_from_bulk`` must report setuptools vs fairchem-data-oc accurately."""

    def test_raises_setuptools_hint_when_pkg_resources_missing(self, tmp_path):
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "fairchem.data.oc.core":
                raise ModuleNotFoundError("pkg_resources")
            return _real_import(name, globals, locals, fromlist, level)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            pytest.raises(DependencyMissingError, match="setuptools"),
        ):
            create_slab_from_bulk(
                "mp-23",
                results_dir=str(tmp_path / "results_test_dep"),
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_raises_fairchem_data_oc_hint_when_fairchem_missing(self, tmp_path):
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "fairchem.data.oc.core":
                raise ModuleNotFoundError("No module named 'fairchem.data.oc'")
            return _real_import(name, globals, locals, fromlist, level)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            pytest.raises(DependencyMissingError, match="fairchem-data-oc"),
        ):
            create_slab_from_bulk(
                "mp-23",
                results_dir=str(tmp_path / "results_test_dep"),
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_bridges_relocated_download_large_files_in_fairchem_227(self, monkeypatch):
        import sys
        import types

        from metalsurfer.surface_prep._surfaces import _import_fairchem_bulk_slab

        fake_dlf = types.ModuleType("fairchem.core.common.download_large_files")
        fake_common = types.ModuleType("fairchem.core.common")
        fake_common.download_large_files = fake_dlf  # type: ignore[attr-defined]
        fake_scripts = types.ModuleType("fairchem.core.scripts")
        fake_core = types.ModuleType("fairchem.core")
        fake_core.common = fake_common  # type: ignore[attr-defined]
        fake_core.scripts = fake_scripts  # type: ignore[attr-defined]
        fake_fc = types.ModuleType("fairchem")
        fake_fc.core = fake_core  # type: ignore[attr-defined]

        sentinel_bulk = object()
        sentinel_slab = object()
        fake_oc_core = types.ModuleType("fairchem.data.oc.core")
        fake_oc_core.Bulk = sentinel_bulk  # type: ignore[attr-defined]
        fake_oc_core.Slab = sentinel_slab  # type: ignore[attr-defined]

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "fairchem.data.oc.core":
                if not hasattr(fake_scripts, "download_large_files"):
                    raise ImportError(
                        "cannot import name 'download_large_files' from "
                        "'fairchem.core.scripts'"
                    )
                return fake_oc_core
            return _real_import(name, globals, locals, fromlist, level)

        with (
            patch.dict(sys.modules),
            patch("builtins.__import__", side_effect=fake_import),
        ):
            sys.modules["fairchem"] = fake_fc
            sys.modules["fairchem.core"] = fake_core
            sys.modules["fairchem.core.common"] = fake_common
            sys.modules["fairchem.core.common.download_large_files"] = fake_dlf
            sys.modules["fairchem.core.scripts"] = fake_scripts
            sys.modules.pop("fairchem.core.scripts.download_large_files", None)
            bulk_cls, slab_cls = _import_fairchem_bulk_slab()

        assert bulk_cls is sentinel_bulk
        assert slab_cls is sentinel_slab
        assert fake_scripts.download_large_files is fake_dlf  # type: ignore[attr-defined]

    def test_preserves_underlying_import_error_inside_fairchem(self, tmp_path):
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "fairchem.data.oc.core":
                raise ImportError("cannot import name 'foo' from 'fairchem.core'")
            return _real_import(name, globals, locals, fromlist, level)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            pytest.raises(DependencyMissingError, match="Underlying error:.*foo"),
        ):
            create_slab_from_bulk(
                "mp-23",
                results_dir=str(tmp_path / "results_test_dep"),
                material_type="slab",
                config=AdsorptionConfig(),
            )


# ---------------------------------------------------------------------------
# FAIRChem missing — calculator setup
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    has_torch,
    reason="torch installed (covered in CI job without torch); patching unreliable when present",
)
class TestMissingFAIRChem:
    def test_setup_single_model_raises(self):
        """setup_single_model must raise DependencyMissingError when torch_sim is missing."""
        import metalsurfer.optimization as omod

        with (
            _reload_with_missing(
                omod,
                {"torch_sim.models": None, "torch_sim.models.fairchem": None},
            ),
            pytest.raises(DependencyMissingError, match="torch-sim"),
        ):
            omod.setup_single_model()

    def test_setup_torchsim_model_raises(self):
        """setup_torchsim_model must raise DependencyMissingError when torch_sim.models is missing."""
        import metalsurfer.optimization as omod

        with (
            _reload_with_missing(
                omod,
                {"torch_sim.models": None, "torch_sim.models.fairchem": None},
            ),
            pytest.raises(DependencyMissingError, match="torch-sim"),
        ):
            omod.setup_torchsim_model()
