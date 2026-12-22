"""Tests for prepare_substrate relaxation option forwarding."""

import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.optimization import TorchSimCalculator
from metalsurfer.surface_prep import Substrate, prepare_substrate

from .conftest import make_slab


def _patch_prepare_substrate(
    monkeypatch,
    *,
    create=True,
    deposit=None,
    alloy=None,
    relax=None,
):
    """Common monkeypatches for prepare_substrate forwarding tests."""
    captured: dict = {}
    fake_calc = object()

    def _fake_setup(
        model_name,
        device,
        task_name="oc25",
        *,
        dispersion="none",
        compute_stress=False,
    ):
        captured["setup"] = (model_name, device)
        captured["setup_task_name"] = task_name
        captured["setup_dispersion"] = dispersion
        captured["setup_compute_stress"] = compute_stress
        return fake_calc, None

    monkeypatch.setattr(
        "metalsurfer.optimization.setup_single_model",
        _fake_setup,
    )

    if create is True:

        def _fake_create(**kwargs):
            captured["create_kwargs"] = kwargs
            return Substrate(make_slab(symbol="Ru"), material_type="slab")

        monkeypatch.setattr(
            "metalsurfer.surface_prep.prep.create_slab_from_bulk",
            _fake_create,
        )
    elif callable(create):
        monkeypatch.setattr(
            "metalsurfer.surface_prep.prep.create_slab_from_bulk",
            create,
        )

    if deposit is not None:
        monkeypatch.setattr(
            "metalsurfer.surface_prep.prep.deposit_adatoms",
            deposit,
        )
    if alloy is not None:
        monkeypatch.setattr(
            "metalsurfer.surface_prep.prep.substitute_alloy",
            alloy,
        )
    if relax is not None:
        monkeypatch.setattr(
            "metalsurfer.surface_prep.prep.relax_substrate",
            relax,
        )
    return captured, fake_calc


def _slab_with_calc(
    *,
    model_name: str = "uma-s-1p1",
    device: str = "cpu",
    task_name: str = "oc20",
) -> tuple[Substrate, TorchSimCalculator]:
    calc = TorchSimCalculator(
        object(),
        model_name=model_name,
        device=device,
        task_name=task_name,
    )
    slab = Substrate(make_slab(symbol="Ru"), material_type="slab")
    slab.atoms.calc = calc
    return slab, calc


def _patch_setup(monkeypatch, return_value=None) -> dict:
    if return_value is None:
        return_value = (object(), None)
    called = {"value": False}

    def _fake_setup(*_args, **_kwargs):
        called["value"] = True
        return return_value

    monkeypatch.setattr(
        "metalsurfer.optimization.setup_single_model",
        _fake_setup,
    )
    return called


def test_prepare_substrate_passes_slab_relaxation_options(monkeypatch):
    captured, fake_calc = _patch_prepare_substrate(monkeypatch)

    prepare_substrate(
        bulk_id="mp-33",
        config=AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20"),
        slab_relaxation_mode="full",
        slab_relaxation_optimizer="bfgs",
        slab_relaxation_fmax=0.03,
        slab_relaxation_steps=111,
        material_type="slab",
    )

    assert captured["setup"] == ("uma-s-1p1", "cpu")
    assert captured["setup_compute_stress"] is True
    assert captured["create_kwargs"]["calculator"] is fake_calc
    assert captured["create_kwargs"]["relaxation_mode"] == "full"
    assert captured["create_kwargs"]["relaxation_optimizer"] == "bfgs"
    assert captured["create_kwargs"]["relaxation_fmax"] == 0.03
    assert captured["create_kwargs"]["relaxation_steps"] == 111


def test_prepare_substrate_passes_adatom_relaxation_options(monkeypatch):
    captured: dict = {}

    def _fake_deposit(
        slab,
        adatom_symbol,
        coverage_fraction,
        calculator=None,
        n_variants=5,
        adsorption_height=1.8,
        seed=None,
        results_dir="results",
        config=None,
        relaxation_mode=None,
        relaxation_optimizer=None,
        relaxation_fmax=None,
        relaxation_steps=None,
        top_layer_tolerance=None,
        **_kwargs,
    ):
        captured["kwargs"] = {
            "calculator": calculator,
            "relaxation_mode": relaxation_mode,
            "relaxation_optimizer": relaxation_optimizer,
            "relaxation_fmax": relaxation_fmax,
            "relaxation_steps": relaxation_steps,
            "top_layer_tolerance": top_layer_tolerance,
        }
        return slab

    _patch_prepare_substrate(monkeypatch, deposit=_fake_deposit)

    prepare_substrate(
        bulk_id="mp-33",
        adatom_symbol="Au",
        adatom_coverage=0.2,
        config=AdsorptionConfig(device="cpu"),
        adatom_relaxation_mode="full",
        adatom_relaxation_optimizer="fire",
        adatom_relaxation_fmax=0.04,
        adatom_relaxation_steps=77,
        material_type="slab",
    )

    assert captured["kwargs"]["calculator"] is not None
    assert captured["kwargs"]["relaxation_mode"] == "full"
    assert captured["kwargs"]["relaxation_optimizer"] == "fire"
    assert captured["kwargs"]["relaxation_fmax"] == 0.04
    assert captured["kwargs"]["relaxation_steps"] == 77


def test_prepare_substrate_forwards_relax_kwargs_for_loaded_slab(monkeypatch):
    captured: dict = {}
    base = Substrate(make_slab(symbol="Ru"), material_type="slab")

    def _fake_relax(slab, calculator, config=None, **kwargs):
        captured["relax_kwargs"] = {
            "calculator": calculator,
            "config": config,
            **kwargs,
        }
        return slab

    shared, fake_calc = _patch_prepare_substrate(
        monkeypatch,
        create=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("should not load bulk")
        ),
        relax=_fake_relax,
    )

    prepare_substrate(
        slab=base,
        config=AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20"),
        slab_relaxation_mode="ionic_only",
        slab_relaxation_optimizer="bfgs",
        slab_relaxation_fmax=0.03,
        slab_relaxation_steps=99,
        material_type="slab",
    )

    assert shared["setup"] == ("uma-s-1p1", "cpu")
    assert shared["setup_compute_stress"] is False
    assert captured["relax_kwargs"]["calculator"] is fake_calc
    assert captured["relax_kwargs"]["relaxation_mode"] == "ionic_only"
    assert captured["relax_kwargs"]["relaxation_optimizer"] == "bfgs"
    assert captured["relax_kwargs"]["relaxation_fmax"] == 0.03
    assert captured["relax_kwargs"]["relaxation_steps"] == 99


def test_prepare_substrate_passes_enforce_top_layer_fraction(monkeypatch):
    captured: dict = {}

    def _fake_alloy(
        slab,
        host_symbol,
        guest_symbol,
        guest_fraction,
        calculator=None,
        n_variants=5,
        seed=None,
        relax=True,
        enforce_top_layer_fraction=False,
        top_layer_tolerance=None,
        config=None,
        results_dir="results",
        **kwargs,
    ):
        captured["enforce_top_layer_fraction"] = enforce_top_layer_fraction
        captured["relax"] = relax
        captured["extra_kwargs"] = kwargs
        return slab

    _patch_prepare_substrate(monkeypatch, alloy=_fake_alloy)

    prepare_substrate(
        bulk_id="mp-33",
        alloy_host="Ru",
        alloy_guest="Cu",
        alloy_fraction=0.5,
        enforce_top_layer_fraction=True,
        config=AdsorptionConfig(device="cpu"),
        material_type="slab",
    )

    assert captured["enforce_top_layer_fraction"] is True


def test_prepare_substrate_slab_input_skips_bulk_load(monkeypatch):
    captured: dict = {}
    base = Substrate(make_slab(symbol="Ru"), material_type="slab")

    def _fake_create(**kwargs):
        captured["create_called"] = True
        return base

    def _fake_deposit(slab, adatom_symbol, coverage_fraction, **kwargs):
        captured["deposit_called"] = True
        return slab

    _patch_prepare_substrate(monkeypatch, create=_fake_create, deposit=_fake_deposit)

    prepare_substrate(
        slab=base,
        adatom_symbol="Sn",
        adatom_coverage=0.1,
        config=AdsorptionConfig(slab_relaxation_mode="none"),
        material_type="slab",
    )

    assert "create_called" not in captured
    assert captured["deposit_called"] is True


def test_finalize_substrate_applies_pbc_and_constraints():
    from ase.constraints import FixAtoms

    from metalsurfer.surface_prep import (
        apply_material_pbc,
        finalize_substrate,
        frozen_indices_from_constraints,
        identify_relaxable_surface_indices,
    )

    base = make_slab()
    base.set_pbc([True, True, True])
    config = AdsorptionConfig()

    finalized = finalize_substrate(
        base,
        config,
        align=False,
        relax_top_layer=True,
        material_type="slab",
    )

    assert list(finalized.atoms.get_pbc()) == [True, True, False]
    assert finalized.atoms.constraints
    assert any(isinstance(c, FixAtoms) for c in finalized.atoms.constraints)

    frozen = set(frozen_indices_from_constraints(finalized.atoms))
    top = set(
        identify_relaxable_surface_indices(
            finalized.atoms, material_type="slab", tolerance=0.5
        )
    )
    assert frozen, "relax_top_layer=True must still freeze subsurface atoms"
    assert frozen.isdisjoint(top), "top-layer atoms must remain free to relax"
    assert frozen | top == set(range(len(finalized.atoms)))

    apply_material_pbc(base, "porous")
    assert list(base.get_pbc()) == [True, True, True]


def test_relax_substrate_clears_finalized(monkeypatch):
    from metalsurfer.surface_prep import finalize_substrate, relax_substrate

    finalized = finalize_substrate(
        make_slab(),
        AdsorptionConfig(),
        align=False,
        relax_top_layer=False,
        material_type="slab",
    )
    assert finalized.finalized is True

    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep._relax_slab_structure",
        lambda atoms, *args, **kwargs: atoms.copy(),
    )
    relaxed = relax_substrate(
        finalized,
        calculator=object(),
        config=AdsorptionConfig(slab_relaxation_mode="ionic_only"),
    )
    assert relaxed.finalized is False

    unchanged = relax_substrate(
        finalized,
        calculator=object(),
        config=AdsorptionConfig(slab_relaxation_mode="none"),
    )
    assert unchanged.finalized is True


def test_prepare_substrate_multi_element_alloy_requires_host(monkeypatch):
    alloy_slab = make_slab(n_layers=1)
    syms = alloy_slab.get_chemical_symbols()
    for i in range(len(syms)):
        if i % 2 == 1:
            syms[i] = "Cu"
    alloy_slab.set_chemical_symbols(syms)

    _patch_prepare_substrate(monkeypatch)

    with pytest.raises(ValueError, match="alloy_host must be set"):
        prepare_substrate(
            slab=Substrate(alloy_slab, material_type="slab"),
            alloy_guest="Au",
            alloy_fraction=0.25,
            material_type="slab",
            config=AdsorptionConfig(device="cpu", slab_relaxation_mode="none"),
        )


def test_prepare_substrate_uses_config_top_layer_tolerance(monkeypatch):
    """Omitting the prep kwarg must fall back to AdsorptionConfig.top_layer_tolerance."""
    from metalsurfer.surface_prep.prep import finalize_substrate

    applied: dict = {}

    def _capture_constraints(atoms, **kwargs):
        applied.update(kwargs)
        return atoms

    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep.apply_surface_constraints",
        _capture_constraints,
    )
    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep.validate_substrate",
        lambda *a, **k: None,
    )
    finalize_substrate(
        Substrate(make_slab(symbol="Ru"), material_type="slab"),
        AdsorptionConfig(device="cpu", top_layer_tolerance=2.1),
        material_type="slab",
        top_layer_tolerance=None,
        relax_top_layer=True,
    )
    assert applied["top_layer_tolerance"] == pytest.approx(2.1)


def test_prepare_substrate_single_element_alloy_infers_host(monkeypatch):
    captured: dict = {}

    def _fake_alloy(
        slab,
        host_symbol,
        guest_symbol,
        guest_fraction,
        calculator=None,
        **kwargs,
    ):
        captured["host_symbol"] = host_symbol
        return slab

    _patch_prepare_substrate(monkeypatch, alloy=_fake_alloy)

    prepare_substrate(
        bulk_id="mp-33",
        alloy_guest="Cu",
        alloy_fraction=0.25,
        config=AdsorptionConfig(device="cpu"),
        material_type="slab",
    )

    assert captured["host_symbol"] == "Ru"


def test_prepare_substrate_relaxes_loaded_slab_before_mods(monkeypatch):
    order: list[str] = []
    base = Substrate(make_slab(symbol="Ru"), material_type="slab")

    def _fake_relax(slab, calculator, config=None, **kwargs):
        order.append("relax")
        return slab

    def _fake_alloy(slab, host_symbol, guest_symbol, guest_fraction, **kwargs):
        order.append("alloy")
        return slab

    def _fake_deposit(slab, adatom_symbol, coverage_fraction, **kwargs):
        order.append("deposit")
        return slab

    _patch_prepare_substrate(
        monkeypatch,
        alloy=_fake_alloy,
        deposit=_fake_deposit,
        relax=_fake_relax,
    )

    prepare_substrate(
        slab=base,
        alloy_host="Ru",
        alloy_guest="Cu",
        alloy_fraction=0.25,
        adatom_symbol="Sn",
        adatom_coverage=0.1,
        config=AdsorptionConfig(device="cpu"),
        slab_relaxation_mode="ionic_only",
        material_type="slab",
    )

    assert order == ["relax", "alloy", "deposit"]


def test_prepare_substrate_reuses_matching_torchsim_calculator(monkeypatch):
    config = AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20")
    base, calc = _slab_with_calc(
        model_name=config.model_name,
        device=config.device,
        task_name=config.task_name,
    )
    setup_called = _patch_setup(monkeypatch)
    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep.relax_substrate",
        lambda slab, *args, **kwargs: slab,
    )

    result = prepare_substrate(
        slab=base,
        config=config,
        slab_relaxation_mode="ionic_only",
        material_type="slab",
    )

    assert setup_called["value"] is False
    assert result.atoms.calc is calc


def test_prepare_substrate_reloads_on_calculator_mismatch(monkeypatch):
    base, _attached = _slab_with_calc(
        model_name="uma-s-1p1", device="cpu", task_name="oc20"
    )
    fresh_calc = object()
    setup_called = _patch_setup(monkeypatch, return_value=(fresh_calc, None))
    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep.relax_substrate",
        lambda slab, *args, **kwargs: slab,
    )

    result = prepare_substrate(
        slab=base,
        config=AdsorptionConfig(model_name="uma-s-1p2", device="cpu", task_name="oc20"),
        slab_relaxation_mode="ionic_only",
        material_type="slab",
    )

    assert setup_called["value"] is True
    assert result.atoms.calc is fresh_calc


def test_prepare_substrate_preserves_calc_when_relaxation_none(monkeypatch):
    config = AdsorptionConfig(
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        slab_relaxation_mode="none",
    )
    base, calc = _slab_with_calc(
        model_name=config.model_name,
        device=config.device,
        task_name=config.task_name,
    )
    setup_called = _patch_setup(monkeypatch)

    result = prepare_substrate(slab=base, config=config, material_type="slab")

    assert setup_called["value"] is False
    assert result.atoms.calc is calc


def test_surface_prep_import_is_lazy_without_torch():
    """Importing metalsurfer.surface_prep.prep must not eagerly import torch."""
    import subprocess
    import sys
    from pathlib import Path

    import metalsurfer.surface_prep as surface_prep

    assert "prepare_substrate" in surface_prep.__dir__()
    assert callable(surface_prep.__getattr__("prepare_substrate"))

    script = (
        "import sys\n"
        "import metalsurfer.surface_prep.prep\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported by prep.py'\n"
        "assert 'metalsurfer.optimization' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_prepare_substrate_forwards_none_relaxation_into_substitute_alloy(monkeypatch):
    captured: dict = {}

    def _fake_alloy(
        slab,
        host_symbol,
        guest_symbol,
        guest_fraction,
        *,
        relax=True,
        relaxation_mode=None,
        **kwargs,
    ):
        _ = (host_symbol, guest_symbol, guest_fraction, kwargs)
        captured["relax"] = relax
        captured["relaxation_mode"] = relaxation_mode
        return slab

    _patch_prepare_substrate(monkeypatch, alloy=_fake_alloy)
    prepare_substrate(
        slab=Substrate(make_slab(symbol="Ru"), material_type="slab"),
        alloy_host="Ru",
        alloy_guest="Cu",
        alloy_fraction=0.25,
        slab_relaxation_mode="none",
        material_type="slab",
        config=AdsorptionConfig(device="cpu"),
    )
    assert captured["relax"] is False
    assert captured["relaxation_mode"] == "none"


def test_prepare_substrate_slab_file_validation_and_at_sign(tmp_path):
    import ase.io

    missing = tmp_path / "does_not_exist.xyz"
    with pytest.raises(FileNotFoundError, match="slab_file"):
        prepare_substrate(
            slab_file=str(missing),
            material_type="slab",
            slab_relaxation_mode="none",
            config=AdsorptionConfig(device="cpu"),
        )

    # Filename containing '@' must not be split as ASE '@index' syntax.
    at_file = tmp_path / "ru_slab@2x2.xyz"
    ase.io.write(str(at_file), make_slab())
    loaded = prepare_substrate(
        slab_file=str(at_file),
        material_type="slab",
        slab_relaxation_mode="none",
        config=AdsorptionConfig(device="cpu"),
    )
    assert len(loaded.atoms) == len(make_slab())

    # Multi-frame trajectory must be rejected without reading all frames.
    multi_file = tmp_path / "traj.xyz"
    ase.io.write(str(multi_file), [make_slab(), make_slab(), make_slab()])
    with pytest.raises(ValueError, match="single structure"):
        prepare_substrate(
            slab_file=str(multi_file),
            material_type="slab",
            slab_relaxation_mode="none",
            config=AdsorptionConfig(device="cpu"),
        )


def test_prepare_substrate_nanoparticle_respects_align_false():
    from .conftest import make_nanoparticle

    np_atoms = make_nanoparticle()
    z_min_before = float(np_atoms.get_positions()[:, 2].min())
    assert z_min_before < -0.5

    preserved = prepare_substrate(
        slab=np_atoms,
        material_type="nanoparticle",
        align=False,
        slab_relaxation_mode="none",
        config=AdsorptionConfig(device="cpu"),
    )
    assert float(preserved.atoms.get_positions()[:, 2].min()) == pytest.approx(
        z_min_before
    )


def test_resize_substrate_for_molecule_preserves_calc_constraints_and_finalizes_atoms():
    from ase import Atoms
    from ase.constraints import FixAtoms

    from metalsurfer.surface_prep import (
        finalize_substrate,
        frozen_indices_from_constraints,
        resize_substrate_for_molecule,
    )

    from .conftest import make_water

    # 1) Bare Atoms even when was_resized=False must be finalized and keep calc.
    bare = make_slab()
    bare.set_pbc([True, True, True])
    sentinel_calc = object()
    bare.calc = sentinel_calc
    not_resized = resize_substrate_for_molecule(
        bare,
        [make_water()],
        AdsorptionConfig(),
        material_type="slab",
    )
    assert not_resized.finalized is True
    assert list(not_resized.atoms.get_pbc()) == [True, True, False]
    assert not_resized.atoms.calc is sentinel_calc

    # 2) Resized substrate prepared with relax_top_layer=True keeps tiled free top layer + calc.
    small = Atoms(
        "Ru8",
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 2.2],
            [1.5, 0.0, 2.2],
            [0.0, 1.5, 2.2],
            [1.5, 1.5, 2.2],
        ],
        cell=[3.0, 3.0, 20.0],
        pbc=[True, True, False],
    )
    small_sub = finalize_substrate(
        small,
        AdsorptionConfig(),
        material_type="slab",
        relax_top_layer=True,
    )
    small_sub.atoms.calc = sentinel_calc
    assert len(frozen_indices_from_constraints(small_sub.atoms)) == 4
    mol = Atoms("C2", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    resized = resize_substrate_for_molecule(small_sub, [mol], AdsorptionConfig())
    assert resized.finalized is True
    assert resized.atoms.calc is sentinel_calc
    assert len(resized.atoms) > len(small)
    frozen_after = frozen_indices_from_constraints(resized.atoms)
    # Half of the atoms (bottom layer of every tile) stay frozen; top layer stays free.
    assert len(frozen_after) == len(resized.atoms) // 2
    assert any(isinstance(c, FixAtoms) for c in resized.atoms.constraints)


def test_prepare_substrate_slab_normalizes_before_relax_and_validates_mod_params(
    monkeypatch,
):
    """slab= input normalizes PBC/vacuum before relax; alloy/adatom args are validated."""
    low_vac = make_slab()
    low_vac.set_pbc([True, True, True])
    cell = low_vac.get_cell().array.copy()
    cell[2, 2] = 8.0
    low_vac.set_cell(cell)

    seen_before_relax: dict = {}

    def _capture_relax(slab_sub, calculator, config=None, **kwargs):
        seen_before_relax["pbc"] = list(slab_sub.atoms.get_pbc())
        seen_before_relax["c_len"] = float(slab_sub.atoms.cell.lengths()[2])
        return slab_sub

    _patch_prepare_substrate(monkeypatch, relax=_capture_relax)
    prepare_substrate(
        slab=low_vac,
        material_type="slab",
        slab_relaxation_mode="ionic_only",
        config=AdsorptionConfig(device="cpu"),
    )
    assert seen_before_relax["pbc"] == [True, True, False]
    assert seen_before_relax["c_len"] >= 18.0

    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="none")
    base = make_slab()
    for bad_frac in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="alloy_fraction"):
            prepare_substrate(
                slab=base,
                alloy_guest="Cu",
                alloy_fraction=bad_frac,  # type: ignore[arg-type]
                material_type="slab",
                config=cfg,
            )
        with pytest.raises(ValueError, match="adatom_coverage"):
            prepare_substrate(
                slab=base,
                adatom_symbol="Cu",
                adatom_coverage=bad_frac,  # type: ignore[arg-type]
                material_type="slab",
                config=cfg,
            )
    with pytest.raises(ValueError, match="alloy_guest"):
        prepare_substrate(
            slab=base, alloy_fraction=0.2, material_type="slab", config=cfg
        )
    with pytest.raises(ValueError, match="adatom_symbol"):
        prepare_substrate(
            slab=base, adatom_coverage=0.2, material_type="slab", config=cfg
        )


def test_compute_frozen_indices_rejects_bare_string_freeze_symbols():
    from metalsurfer.surface_prep import compute_frozen_indices

    slab = make_slab(symbol="Ru")
    for bad in ("Ru", "", b"Ru"):
        with pytest.raises(
            ValueError,
            match="freeze_symbols must be a sequence of element symbols, not a bare string",
        ):
            compute_frozen_indices(
                slab,
                freeze_symbols=bad,  # type: ignore[arg-type]
                material_type="slab",
            )


def test_prepare_substrate_bulk_id_clears_fairchem_partial_constraints_while_slab_preserves_caller(
    monkeypatch,
):
    from ase.constraints import FixAtoms

    from metalsurfer.surface_prep import frozen_indices_from_constraints

    def _fake_create_with_partial_fix(**_kwargs):
        atoms = make_slab(symbol="Ru", n_layers=3)
        atoms.set_constraint(FixAtoms(indices=[0, 1, 2]))
        return Substrate(atoms, material_type="slab")

    _patch_prepare_substrate(monkeypatch, create=_fake_create_with_partial_fix)
    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="none")

    from_bulk = prepare_substrate(
        bulk_id="mp-33",
        material_type="slab",
        config=cfg,
    )
    assert frozen_indices_from_constraints(from_bulk.atoms) == list(
        range(len(from_bulk.atoms))
    )

    caller_slab = make_slab(symbol="Ru", n_layers=3)
    caller_slab.set_constraint(FixAtoms(indices=[0, 1, 2]))
    from_slab = prepare_substrate(
        slab=caller_slab,
        material_type="slab",
        config=cfg,
    )
    assert frozen_indices_from_constraints(from_slab.atoms) == [0, 1, 2]


def test_anchor_atoms_bottom_rejects_empty_atoms():
    from ase import Atoms

    from metalsurfer.exceptions import GeometryValidationError
    from metalsurfer.surface_prep.prep import _anchor_atoms_bottom

    with pytest.raises(GeometryValidationError, match="Substrate has no atoms"):
        _anchor_atoms_bottom(Atoms())
