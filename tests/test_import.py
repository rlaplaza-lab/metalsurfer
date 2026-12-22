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


def test_typed_models_importable():
    """Typed models can be imported directly from the package."""
    import metalsurfer
    from metalsurfer import (
        BindingCampaignResult,
        MoleculeCampaignSummary,
        MoleculeSummary,
        ReferenceEnergies,
        ScreeningResult,
        ScreeningRunResult,
    )

    exported_models = {
        "ReferenceEnergies": ReferenceEnergies,
        "BindingCampaignResult": BindingCampaignResult,
        "MoleculeCampaignSummary": MoleculeCampaignSummary,
        "ScreeningResult": ScreeningResult,
        "MoleculeSummary": MoleculeSummary,
        "ScreeningRunResult": ScreeningRunResult,
    }
    assert set(exported_models).issubset(set(metalsurfer.__all__))
    assert all(isinstance(symbol, type) for symbol in exported_models.values())


def test_campaign_entry_points_in_all():
    """Primary run_* APIs are listed in __all__ for discoverability."""
    import metalsurfer

    for name in (
        "run_adsorption",
        "run_adsorption_bo",
        "run_saturation",
        "run_saturation_bo",
        "run_campaign",
        "load_campaign_yaml",
        "CampaignDocument",
    ):
        assert name in metalsurfer.__all__


def test_min_calculator_cell_c_ang_exported():
    import metalsurfer

    assert "MIN_CALCULATOR_CELL_C_ANG" in metalsurfer.__all__
    assert metalsurfer.MIN_CALCULATOR_CELL_C_ANG == 18.0


def test_results_dir_for_exported():
    """results_dir_for is a public export; path shape is covered in observability."""
    import metalsurfer

    assert "results_dir_for" in metalsurfer.__all__
    assert callable(metalsurfer.results_dir_for)


def test_exceptions_importable():
    """Exception classes can be imported directly from the package."""
    from metalsurfer import (
        DependencyMissingError,
        GeometryValidationError,
        OptimizationError,
    )

    assert issubclass(DependencyMissingError, RuntimeError)
    assert issubclass(GeometryValidationError, ValueError)
    assert issubclass(OptimizationError, RuntimeError)


def test_lazy_getattr_loads_module():
    """Lazy __getattr__ loads submodules on first access of deferred symbols."""
    import metalsurfer

    prepare = metalsurfer.prepare_substrate
    assert callable(prepare)


def test_surface_prep_import_path():
    """Surface-prep helpers are available under the unified surface_prep module."""
    from metalsurfer.surface_prep import (
        Substrate,
        accept_substrate_for_api,
        apply_material_pbc,
        auto_resize_substrate_for_molecule,
        create_slab_from_atoms,
        create_slab_from_bulk,
        deposit_adatoms,
        finalize_substrate,
        prepare_substrate,
        relax_substrate,
        resize_substrate_for_molecule,
        substitute_alloy,
        validate_substrate,
    )

    assert Substrate.__name__ == "Substrate"
    assert callable(create_slab_from_bulk)
    assert callable(create_slab_from_atoms)
    assert callable(substitute_alloy)
    assert callable(deposit_adatoms)
    assert callable(prepare_substrate)
    assert callable(finalize_substrate)
    assert callable(relax_substrate)
    assert callable(apply_material_pbc)
    assert callable(validate_substrate)
    assert callable(accept_substrate_for_api)
    assert callable(auto_resize_substrate_for_molecule)
    assert callable(resize_substrate_for_molecule)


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
    """Importing metalsurfer (and metalsurfer.conformers) must not eagerly pull
    in torch or sklearn — both are heavy and must stay lazy."""
    script = (
        "import sys, metalsurfer, metalsurfer.conformers\n"
        "assert 'torch' not in sys.modules, 'torch imported at package import'\n"
        "assert 'sklearn' not in sys.modules, 'sklearn imported at package import'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert result.returncode == 0, result.stderr


def test_quick_collection_does_not_probe_mlip_stack():
    """``pytest -m quick`` must not import FairChem or initialize CUDA."""
    root = Path(__file__).resolve().parent.parent
    script = """
import sys
import pytest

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
    "-q",
    "--override-ini", "addopts=",
])
assert "tests.optional_deps" not in sys.modules, "optional_deps imported"
assert "fairchem" not in sys.modules, "fairchem imported"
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
