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

    def _fake_setup(model_name, device, task_name="oc25", *, dispersion="none"):
        captured["setup"] = (model_name, device)
        captured["setup_task_name"] = task_name
        captured["setup_dispersion"] = dispersion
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
    ):
        captured["enforce_top_layer_fraction"] = enforce_top_layer_fraction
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
