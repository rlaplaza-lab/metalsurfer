"""Tests that core imports work without optional heavy dependencies."""

import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest


@contextmanager
def _isolated_metalsurfer_modules():
    saved = {
        mod_name: module
        for mod_name, module in sys.modules.items()
        if mod_name.startswith("metalsurfer")
    }
    for mod_name in list(saved):
        del sys.modules[mod_name]
    try:
        yield
    finally:
        for mod_name in list(sys.modules):
            if mod_name.startswith("metalsurfer"):
                del sys.modules[mod_name]
        sys.modules.update(saved)


def test_core_import_without_heavy_deps(monkeypatch):
    """Importing metalsurfer must succeed even if torch/fairchem/rdkit
    are unavailable.  The lazy __getattr__ should defer those imports.
    """
    blocked = {
        "torch",
        "torch_sim",
        "torch_sim.autobatching",
        "torch_sim.constraints",
        "torch_sim.models",
        "torch_sim.models.fairchem",
        "fairchem",
        "fairchem.core",
        "fairchem.data",
        "fairchem.data.oc",
        "fairchem.data.oc.core",
        "rdkit",
        "rdkit.Chem",
        "sklearn",
        "sklearn.neighbors",
    }

    original_import = (
        __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__
    )

    def _blocking_import(name, *args, **kwargs):
        top = name.split(".")[0]
        if name in blocked or top in blocked:
            raise ImportError(f"Blocked for test: {name}")
        return original_import(name, *args, **kwargs)

    with _isolated_metalsurfer_modules(), monkeypatch.context() as m:
        m.setattr("builtins.__import__", _blocking_import)
        import metalsurfer

        assert hasattr(metalsurfer, "AdsorptionConfig")
        assert hasattr(metalsurfer, "ReferenceEnergies")
        assert hasattr(metalsurfer, "ScreeningResult")
        assert hasattr(metalsurfer, "DependencyMissingError")

        cfg = metalsurfer.AdsorptionConfig(num_conformers=3)
        assert cfg.num_conformers == 3


def test_public_exports_and_models_importable():
    """Typed models, campaign entrypoints, and constants are listed in __all__."""
    import metalsurfer

    expected_types = (
        "ReferenceEnergies",
        "BindingCampaignResult",
        "MoleculeCampaignSummary",
        "ScreeningResult",
        "MoleculeSummary",
        "ScreeningRunResult",
        "CampaignDocument",
    )
    expected_callables = (
        "run_adsorption",
        "run_adsorption_bo",
        "run_saturation",
        "run_saturation_bo",
        "run_campaign",
        "load_campaign_yaml",
        "results_dir_for",
    )
    all_set = set(metalsurfer.__all__)
    assert set(expected_types).issubset(all_set)
    assert set(expected_callables).issubset(all_set)
    assert all(isinstance(getattr(metalsurfer, n), type) for n in expected_types)
    assert all(callable(getattr(metalsurfer, n)) for n in expected_callables)
    assert "MIN_CALCULATOR_CELL_C_ANG" in all_set
    assert metalsurfer.MIN_CALCULATOR_CELL_C_ANG == 18.0


def test_exceptions_importable():
    """Exception classes can be imported directly from the package with messages."""
    from metalsurfer import (
        DependencyMissingError,
        GeometryValidationError,
        OptimizationError,
    )

    assert issubclass(DependencyMissingError, RuntimeError)
    assert issubclass(GeometryValidationError, ValueError)
    assert issubclass(OptimizationError, RuntimeError)

    exc = DependencyMissingError("torch", "setup_calculator", "pip install torch")
    assert "torch" in str(exc) and "setup_calculator" in str(exc)
    assert "pip install torch" in str(exc)
    assert exc.dependency == "torch" and exc.feature == "setup_calculator"

    exc_no_hint = DependencyMissingError("fairchem", "some_function")
    assert "fairchem" in str(exc_no_hint) and isinstance(exc_no_hint, RuntimeError)

    geom_exc = GeometryValidationError("atoms too close: 0.3 A")
    assert "0.3 A" in str(geom_exc) and geom_exc.reason == "atoms too close: 0.3 A"

    opt_exc = OptimizationError("did not converge after 200 steps")
    assert "200 steps" in str(opt_exc) and opt_exc.reason == (
        "did not converge after 200 steps"
    )


def test_lazy_getattr_loads_module():
    """Lazy __getattr__ loads submodules on first access of deferred symbols."""
    with _isolated_metalsurfer_modules():
        import metalsurfer

        assert "metalsurfer.surface_prep" not in sys.modules
        prepare = metalsurfer.prepare_substrate
        assert callable(prepare)
        assert "metalsurfer.surface_prep" in sys.modules


def test_removed_surface_prep_aliases_are_not_exported():
    import metalsurfer
    import metalsurfer.surface_prep as surface_prep

    removed = (
        "prepare_slab",
        "resize_slab_for_molecule",
        "auto_resize_slab_for_molecule",
        "SlabContainer",
        "coerce_slab_container",
    )
    for name in removed:
        assert name not in surface_prep.__all__
        with pytest.raises(AttributeError, match=name):
            _ = getattr(surface_prep, name)
        with pytest.raises(AttributeError, match=name):
            _ = getattr(metalsurfer, name)


def test_surface_prep_all_is_static_and_complete():
    """surface_prep.__all__ must be a static literal and cover every lazy export."""
    import metalsurfer.surface_prep as surface_prep

    # The static __all__ must list exactly the names the module lazily exposes.
    expected = {name for names in surface_prep._LAZY_MODULES.values() for name in names}
    assert set(surface_prep.__all__) == expected
    assert isinstance(surface_prep.__all__, list)


def test_root_dir_lists_lazy_all_before_access():
    """dir(metalsurfer) includes every __all__ name before any lazy getattr."""
    with _isolated_metalsurfer_modules():
        import metalsurfer

        names = dir(metalsurfer)
        for name in metalsurfer.__all__:
            assert name in names, f"{name!r} missing from dir() before access"


def test_placement_all_lists_public_reexports_only():
    """placement.__all__ lists re-exported APIs and omits submodule names."""
    from metalsurfer import placement

    expected = {
        "material_aware_pbc",
        "distribute_placement_budget",
        "enumerate_placement_specs",
        "estimate_placement_spec_capacity",
        "generate_placement_from_spec",
        "generate_placement_from_spec_with_reason",
        "calculate_min_distance",
        "check_initial_placement_distance",
        "generate_placement_from_pose",
        "top_layer_mask_by_normal",
        "get_hollow_sites_for_adatoms",
        "get_symmetry_aware_sites",
        "get_unified_sites",
    }
    assert set(placement.__all__) == expected
    for submodule in ("pose", "generators", "site_enumeration", "geometry"):
        assert submodule not in placement.__all__
    for name in placement.__all__:
        assert getattr(placement, name) is not None


def test_not_exported_at_top_level():
    """These names are not top-level metalsurfer attrs (some live under surface_prep).

    create_slab_from_bulk / deposit_adatoms remain available via
    metalsurfer.surface_prep; this only guards against accidental top-level exports.
    """
    import metalsurfer

    assert metalsurfer.Substrate is metalsurfer.surface_prep.Substrate

    removed = (
        "precompute_results",
        "results_dir",
        "setup_directories",
        "process_molecule",
        "create_slab_from_bulk",
        "deposit_adatoms",
        "clear_unique_sites_cache",
        "clear_site_context_cache",
    )
    for name in removed:
        with pytest.raises(AttributeError, match=f"has no attribute {name!r}"):
            _ = getattr(metalsurfer, name)


def test_removed_internal_modules_are_gone():
    """Deleted helper modules must not remain importable."""
    import importlib.util

    assert importlib.util.find_spec("metalsurfer._timing") is None


def test_lazy_getattr_raises_for_unknown():
    """Lazy __getattr__ raises AttributeError for unknown attributes."""
    import metalsurfer

    with pytest.raises(AttributeError, match="has no attribute '_nonexistent'"):
        _ = metalsurfer._nonexistent


def test_import_does_not_load_torch_or_sklearn():
    """Importing core/prep/schema/conformers must not eagerly attempt to import torch or sklearn."""
    script = """
import sys

class _BlockImports:
    _BLOCKED = ("torch", "torch_sim", "fairchem", "sklearn")
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in self._BLOCKED:
            raise AssertionError(f"forbidden eager import attempted: {fullname}")
        return None

sys.meta_path.insert(0, _BlockImports())
import metalsurfer
import metalsurfer.conformers
import metalsurfer.surface_prep.prep
import metalsurfer.campaign_schema

assert "metalsurfer.optimization" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert result.returncode == 0, result.stderr


def test_quick_collection_does_not_probe_mlip_stack():
    """``pytest -m quick`` must not attempt to import FairChem or initialize CUDA."""
    root = Path(__file__).resolve().parent.parent
    script = """
import sys
import pytest

class _BlockMlipImports:
    _BLOCKED = ("fairchem",)
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in self._BLOCKED:
            raise AssertionError(f"forbidden FairChem import during quick collection: {fullname}")
        return None

sys.meta_path.insert(0, _BlockMlipImports())
modules = [
    "tests/test_dependency_behavior.py",
    "tests/test_integration_mlip_pipeline.py",
    "tests/test_integration_mlip_cpu_smoke.py",
    "tests/test_bayesian.py",
]
status = pytest.main([
    *modules,
    "-m", "quick",
    "--collect-only",
    "-p", "no:cacheprovider",
    "-p", "no:qt",
    "-q",
    "--override-ini", "addopts=",
])
assert "tests.optional_deps" not in sys.modules, "optional_deps imported"
torch = sys.modules.get("torch")
if torch is not None and hasattr(torch, "cuda"):
    assert not torch.cuda.is_initialized(), "CUDA context initialized at collection"
if status not in (0, 5):
    raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(root),
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
