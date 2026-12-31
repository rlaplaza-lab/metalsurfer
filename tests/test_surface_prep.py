"""Tests for prepare_substrate relaxation option forwarding."""

import ase.io
import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.optimization import TorchSimCalculator
from metalsurfer.surface_prep import Substrate, prepare_substrate

from .conftest import StubCalculator, make_slab, make_substrate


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
    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep._save_reference_slab_artifacts",
        lambda atoms, **kw: captured.setdefault("saved_artifacts", []).append(
            (atoms.copy(), kw)
        ),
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


@pytest.mark.parametrize(
    ("target", "relax_mode", "expect_stress", "prep_kw", "opt", "fmax", "steps"),
    [
        (
            "create",
            "full",
            True,
            {"bulk_id": "mp-33"},
            "bfgs",
            0.03,
            111,
        ),
        (
            "relax",
            "ionic_only",
            False,
            {"slab": "base"},
            "bfgs",
            0.03,
            99,
        ),
        (
            "deposit",
            "full",
            True,
            {"bulk_id": "mp-33", "adatom_symbol": "Au", "adatom_coverage": 0.2},
            "fire",
            0.04,
            77,
        ),
    ],
    ids=["bulk_create", "loaded_relax", "adatom_deposit"],
)
def test_prepare_substrate_forwards_relaxation_options(
    monkeypatch, target, relax_mode, expect_stress, prep_kw, opt, fmax, steps
):
    captured: dict = {}
    base = Substrate(make_slab(symbol="Ru"), material_type="slab")
    kwargs = {k: (base if v == "base" else v) for k, v in prep_kw.items()}
    patch_kw: dict = {}
    if target == "relax":
        patch_kw["create"] = lambda **_k: (_ for _ in ()).throw(
            AssertionError("should not load bulk")
        )
        patch_kw["relax"] = lambda slab, calculator, config=None, **kw: (
            captured.setdefault("fwd", {"calculator": calculator, **kw}),
            slab,
        )[1]
    elif target == "deposit":
        patch_kw["deposit"] = lambda slab, *_a, **kw: (
            captured.setdefault("fwd", kw),
            slab,
        )[1]

    shared, fake_calc = _patch_prepare_substrate(monkeypatch, **patch_kw)
    prefix = "adatom_relaxation" if target == "deposit" else "slab_relaxation"
    prepare_substrate(
        **kwargs,
        config=AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20"),
        **{
            f"{prefix}_mode": relax_mode,
            f"{prefix}_optimizer": opt,
            f"{prefix}_fmax": fmax,
            f"{prefix}_steps": steps,
        },
        material_type="slab",
    )
    fwd = shared["create_kwargs"] if target == "create" else captured["fwd"]
    assert shared["setup"] == ("uma-s-1p1", "cpu")
    assert shared["setup_compute_stress"] is expect_stress
    assert fwd["calculator"] is fake_calc
    assert fwd["relaxation_mode"] == relax_mode
    assert fwd["relaxation_optimizer"] == opt
    assert fwd["relaxation_fmax"] == fmax
    assert fwd["relaxation_steps"] == steps


@pytest.mark.parametrize(
    ("prep_kw", "expected"),
    [
        (
            {
                "bulk_id": "mp-33",
                "alloy_host": "Ru",
                "alloy_guest": "Cu",
                "alloy_fraction": 0.5,
                "enforce_top_layer_fraction": True,
            },
            {"enforce_top_layer_fraction": True},
        ),
        (
            {"bulk_id": "mp-33", "alloy_guest": "Cu", "alloy_fraction": 0.25},
            {"host_symbol": "Ru"},
        ),
        (
            {
                "slab": "base",
                "alloy_host": "Ru",
                "alloy_guest": "Cu",
                "alloy_fraction": 0.25,
                "slab_relaxation_mode": "none",
            },
            {"relaxation_mode": "none"},
        ),
    ],
    ids=["enforce_top_layer_fraction", "infer_single_host", "forward_none_relax"],
)
def test_prepare_substrate_alloy_option_forwarding(monkeypatch, prep_kw, expected):
    captured: dict = {}

    def _fake_alloy(slab, host_symbol, guest_symbol, guest_fraction, **kwargs):
        _ = (guest_symbol, guest_fraction)
        captured["host_symbol"] = host_symbol
        captured.update(kwargs)
        return slab

    _patch_prepare_substrate(monkeypatch, alloy=_fake_alloy)
    base = Substrate(make_slab(symbol="Ru"), material_type="slab")
    kwargs = {k: (base if v == "base" else v) for k, v in prep_kw.items()}
    prepare_substrate(
        **kwargs, config=AdsorptionConfig(device="cpu"), material_type="slab"
    )
    for k, v in expected.items():
        assert captured[k] == v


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

    from metalsurfer.placement._material import material_aware_pbc
    from metalsurfer.surface_prep import (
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

    base.set_pbc(material_aware_pbc("porous"))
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


@pytest.mark.parametrize(
    ("config_model", "expect_reload"),
    [("uma-s-1p1", False), ("uma-s-1p2", True)],
    ids=["reuse_matching", "reload_mismatch"],
)
def test_prepare_substrate_torchsim_calculator_reuse(
    monkeypatch, config_model, expect_reload
):
    base, attached = _slab_with_calc(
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
        config=AdsorptionConfig(
            model_name=config_model, device="cpu", task_name="oc20"
        ),
        slab_relaxation_mode="ionic_only",
        material_type="slab",
    )

    assert setup_called["value"] is expect_reload
    assert result.atoms.calc is (fresh_calc if expect_reload else attached)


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


def test_prepare_substrate_slab_file_validation_and_at_sign(tmp_path):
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
    with pytest.raises(ValueError, match="single structure, got multiple frames"):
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

    # 1) Bare Atoms when was_resized=False: finalized, and TorchSimCalculator
    # whose check_state matches (ignoring slab [T,T,T] -> [T,T,F]) is preserved.
    bare = make_slab()
    bare.set_pbc([True, True, True])
    model_obj = object()
    bare_ts_calc = TorchSimCalculator.from_precomputed(
        model_obj,
        bare,
        energy=-42.5,
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    bare.calc = bare_ts_calc
    not_resized = resize_substrate_for_molecule(
        bare,
        [make_water()],
        AdsorptionConfig(),
        material_type="slab",
    )
    assert not_resized.finalized is True
    assert list(not_resized.atoms.get_pbc()) == [True, True, False]
    assert not_resized.atoms.calc is bare_ts_calc
    assert not_resized.atoms.get_potential_energy() == pytest.approx(-42.5)

    # Non-TorchSim ASE calculator whose check_state matches is preserved;
    # one whose check_state disagrees (e.g., stale PBC) is not aliased.
    from ase.calculators.emt import EMT

    bare_match = make_slab(symbol="Cu")
    emt_match = EMT()
    bare_match.calc = emt_match
    _ = bare_match.get_potential_energy()
    kept_emt = resize_substrate_for_molecule(
        bare_match,
        [make_water()],
        AdsorptionConfig(),
        material_type="slab",
    )
    assert kept_emt.atoms.calc is emt_match

    bare_stale = make_slab(symbol="Cu")
    bare_stale.set_pbc([True, True, True])
    emt_stale = EMT()
    bare_stale.calc = emt_stale
    _ = bare_stale.get_potential_energy()
    dropped_emt = resize_substrate_for_molecule(
        bare_stale,
        [make_water()],
        AdsorptionConfig(),
        material_type="slab",
    )
    assert dropped_emt.atoms.calc is None

    # 2) Resized substrate prepared with relax_top_layer=True keeps tiled free
    # top layer and wraps TorchSimCalculator freshly without aliasing or
    # corrupting source_calc cached energy on the original Substrate.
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
    orig_ts_calc = TorchSimCalculator.from_precomputed(
        model_obj,
        small_sub.atoms,
        energy=-88.0,
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    small_sub.atoms.calc = orig_ts_calc
    assert len(frozen_indices_from_constraints(small_sub.atoms)) == 4
    mol = Atoms("C2", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    resized = resize_substrate_for_molecule(small_sub, [mol], AdsorptionConfig())
    assert resized.finalized is True
    assert isinstance(resized.atoms.calc, TorchSimCalculator)
    assert resized.atoms.calc is not orig_ts_calc
    assert resized.atoms.calc._model is model_obj
    assert resized.atoms.calc._model_name == "uma-s-1p1"
    assert resized.atoms.calc._compute_stress is True
    assert resized.atoms.calc.results == {}
    # Mutating resized calculator results must not corrupt original cached energy.
    resized.atoms.calc.results = {"energy": -999.0}
    assert small_sub.atoms.calc is orig_ts_calc
    assert small_sub.atoms.get_potential_energy() == pytest.approx(-88.0)
    assert len(resized.atoms) > len(small)
    frozen_after = frozen_indices_from_constraints(resized.atoms)
    # Half of the atoms (bottom layer of every tile) stay frozen; top layer stays free.
    assert len(frozen_after) == len(resized.atoms) // 2
    assert any(isinstance(c, FixAtoms) for c in resized.atoms.constraints)

    # Non-TorchSim calculator on a resized supercell must NOT be aliased.
    small_stub_sub = finalize_substrate(
        small,
        AdsorptionConfig(),
        material_type="slab",
        relax_top_layer=True,
    )
    orig_stub = StubCalculator(energy=-12.0)
    small_stub_sub.atoms.calc = orig_stub
    assert small_stub_sub.atoms.get_potential_energy() == pytest.approx(-12.0)
    resized_stub = resize_substrate_for_molecule(
        small_stub_sub, [mol], AdsorptionConfig()
    )
    assert resized_stub.atoms.calc is None
    assert small_stub_sub.atoms.calc is orig_stub
    assert small_stub_sub.atoms.get_potential_energy() == pytest.approx(-12.0)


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


def test_prepare_substrate_bulk_id_applies_default_freeze_while_slab_preserves_caller(
    monkeypatch,
):
    from ase.constraints import FixAtoms

    from metalsurfer.surface_prep import frozen_indices_from_constraints

    def _fake_create_unconstrained(**_kwargs):
        atoms = make_slab(symbol="Ru", n_layers=3)
        atoms.set_constraint()
        return Substrate(atoms, material_type="slab")

    _patch_prepare_substrate(monkeypatch, create=_fake_create_unconstrained)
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


def test_resize_substrate_for_molecule_calculator_reattach():
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from metalsurfer.surface_prep.prep import (
        finalize_substrate,
        resize_substrate_for_molecule,
    )

    slab = make_slab(symbol="Cu", nx=2, ny=2, n_layers=2)
    # resize_substrate_for_molecule reattaches calculator when unresized, clears when resized.
    cfg_small_sep = AdsorptionConfig(
        slab_relaxation_mode="none", min_pbc_image_separation=1.0
    )
    anchored = finalize_substrate(
        slab, cfg_small_sep, material_type="slab", align=False
    )
    anchored.atoms.calc = SinglePointCalculator(anchored.atoms, energy=-1.0)
    mol = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    prepared = resize_substrate_for_molecule(
        anchored,
        [mol],
        cfg_small_sep,
        material_type="slab",
        relax_top_layer=True,
    )
    assert prepared.finalized is True
    assert prepared.atoms.calc is anchored.atoms.calc
    # When supercell expansion occurs, stale calculator is intentionally detached.
    resized = resize_substrate_for_molecule(
        anchored,
        [mol],
        AdsorptionConfig(slab_relaxation_mode="none", min_pbc_image_separation=8.0),
        material_type="slab",
    )
    assert resized.atoms.calc is None


def test_prepare_substrate_rejects_miller_or_supercell_without_bulk_id():
    cfg = AdsorptionConfig(slab_relaxation_mode="none")
    slab = make_slab(symbol="Ru", n_layers=2)
    for extra in ({"supercell": (3, 3, 1)}, {"miller_indices": (1, 1, 1)}):
        with pytest.raises(ValueError, match="bulk_id"):
            prepare_substrate(slab=slab, material_type="slab", config=cfg, **extra)


def test_step_by_step_apis_normalize_pbc_and_guard_cell_relax(monkeypatch, tmp_path):
    """relax_substrate, substitute_alloy, and deposit_adatoms normalize PBC & guard cell relax."""
    from metalsurfer.surface_prep import (
        deposit_adatoms,
        relax_substrate,
        substitute_alloy,
    )
    from metalsurfer.surface_prep._surfaces import (
        _can_relax_with_torchsim,
        _relax_slab_structure,
    )

    from .conftest import make_nanoparticle

    # [T, T, T] slab from POSCAR/CIF must normalize to [T, T, F] in step-by-step APIs.
    ttt_slab = make_slab(nx=3, ny=3, n_layers=2, symbol="Ru")
    ttt_slab.set_pbc([True, True, True])
    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="none")

    seen_relax_pbc: list[list[bool]] = []

    def _capture_relax(atoms, *_a, **kw):
        seen_relax_pbc.append([bool(x) for x in atoms.get_pbc()])
        assert kw.get("material_type") == "slab"
        return atoms.copy()

    monkeypatch.setattr(
        "metalsurfer.surface_prep.prep._relax_slab_structure", _capture_relax
    )
    relaxed = relax_substrate(
        ttt_slab,
        calculator=StubCalculator(),
        config=AdsorptionConfig(device="cpu", slab_relaxation_mode="ionic_only"),
        material_type="slab",
    )
    assert seen_relax_pbc == [[True, True, False]]
    assert list(relaxed.atoms.get_pbc()) == [True, True, False]

    alloyed = substitute_alloy(
        ttt_slab,
        "Ru",
        "Cu",
        guest_fraction=0.25,
        calculator=StubCalculator(energy=-1.0),
        relaxation_mode="none",
        material_type="slab",
        config=cfg,
        results_dir=str(tmp_path / "alloy"),
    )
    assert list(alloyed.atoms.get_pbc()) == [True, True, False]

    deposited = deposit_adatoms(
        ttt_slab,
        "Cu",
        coverage_fraction=0.2,
        calculator=None,
        material_type="slab",
        config=cfg,
        results_dir=str(tmp_path / "adatom"),
    )
    assert list(deposited.atoms.get_pbc()) == [True, True, False]

    # _can_relax_with_torchsim refuses cell_only/full for material_type="slab" even with [T, T, T].
    ts_calc = TorchSimCalculator(
        object(),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    for mode in ("cell_only", "full"):
        assert (
            _can_relax_with_torchsim(
                [ttt_slab], ts_calc, mode=mode, material_type="slab"
            )
            is False
        )

    # Nanoparticle with [T, T, T] PBC still rejects cell_only / full when material_type="nanoparticle".
    np_ttt = make_nanoparticle()
    np_ttt.set_pbc([True, True, True])
    for mode in ("cell_only", "full"):
        with pytest.raises(ValueError, match="not supported on non-periodic"):
            _relax_slab_structure(
                np_ttt,
                StubCalculator(),
                mode=mode,
                optimizer_name="lbfgs",
                fmax=0.05,
                steps=2,
                material_type="nanoparticle",
            )


def test_prepare_substrate_preserves_precomputed_torchsim_energy(monkeypatch):
    """Precomputed TorchSim slab energy survives align (no-op) + finalize_substrate."""
    from metalsurfer.surface_prep import (
        apply_surface_constraints,
        ensure_slab_z_alignment,
    )

    model = object()
    base_calc = TorchSimCalculator(
        model, model_name="uma-s-1p1", device="cpu", task_name="oc20"
    )
    slab = make_slab(symbol="Ru")
    slab = ensure_slab_z_alignment(slab)
    pre_calc = TorchSimCalculator.from_precomputed(
        model,
        slab,
        energy=-42.5,
        forces=np.zeros((len(slab), 3)),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
    )
    slab.calc = pre_calc

    # No-op alignment and constraint application keep precomputed calc.
    aligned_same = ensure_slab_z_alignment(slab)
    assert aligned_same.calc is pre_calc
    constrained = apply_surface_constraints(aligned_same, material_type="slab")
    assert constrained.calc is pre_calc

    # Translating slab drops precomputed calc so stale energy is not reused.
    shifted = slab.copy()
    shifted.translate((0.0, 0.0, 2.0))
    shifted.calc = pre_calc
    assert ensure_slab_z_alignment(shifted).calc is None

    # End-to-end prepare_substrate preserves precomputed calc from relaxation.
    monkeypatch.setattr(
        "metalsurfer.optimization.setup_single_model",
        lambda *_a, **_k: (base_calc, model),
    )

    def _fake_relax(container, _calc, _cfg, **_kw):
        out_atoms = container.atoms.copy()
        out_atoms.calc = TorchSimCalculator.from_precomputed(
            model,
            out_atoms,
            energy=-99.25,
            forces=np.zeros((len(out_atoms), 3)),
            model_name="uma-s-1p1",
            device="cpu",
            task_name="oc20",
        )
        return Substrate(out_atoms, material_type=container.material_type)

    monkeypatch.setattr("metalsurfer.surface_prep.prep.relax_substrate", _fake_relax)
    finalized = prepare_substrate(
        slab=make_slab(symbol="Ru"),
        material_type="slab",
        slab_relaxation_mode="ionic_only",
        config=AdsorptionConfig(model_name="uma-s-1p1", device="cpu", task_name="oc20"),
    )
    assert isinstance(finalized.atoms.calc, TorchSimCalculator)
    assert finalized.atoms.calc is not base_calc
    assert finalized.atoms.get_potential_energy() == pytest.approx(-99.25)


def test_ensure_stress_calculator_warning_and_rank_variants_guards(
    monkeypatch, caplog, tmp_path
):
    """_ensure_stress_calculator warns on duplicate model; _rank_alloy_variants guards NaN & identity."""
    import logging

    from metalsurfer.surface_prep import _surfaces as surf_mod

    non_stress_calc = TorchSimCalculator(
        object(),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=False,
    )
    upgraded_calc = TorchSimCalculator(
        object(),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    monkeypatch.setattr(
        "metalsurfer.optimization.setup_single_model",
        lambda *_a, **_k: (upgraded_calc, upgraded_calc._model),
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        out = surf_mod._ensure_stress_calculator(
            non_stress_calc, mode="full", config=AdsorptionConfig(device="cpu")
        )
    assert out is upgraded_calc
    assert "duplicate compute_stress=True model" in caplog.text

    # Cached energy from a different calculator/model must NOT be reused.
    v1 = make_slab(symbol="Ru")
    other_calc = TorchSimCalculator.from_precomputed(
        object(), v1, energy=-999.0, forces=None
    )
    v1.calc = other_calc
    assert (
        surf_mod._has_valid_cached_energy(
            v1, allow_slab_pbc_flip=True, calculator=non_stress_calc
        )
        is False
    )
    stub_a = StubCalculator(energy=-1.0)
    stub_b = StubCalculator(energy=-2.0)
    v1.calc = stub_a
    stub_a.results = {"energy": -1.0}
    assert surf_mod._has_valid_cached_energy(v1, calculator=stub_a) is True
    assert surf_mod._has_valid_cached_energy(v1, calculator=stub_b) is False


def test_pbc_unwrap_frozen_mic_warn_fixatoms_and_minimum_repeats_degeneracy(caplog):
    import logging

    from ase import Atoms
    from ase.constraints import FixAtoms

    from metalsurfer.exceptions import GeometryValidationError
    from metalsurfer.surface_prep import _surfaces as surf_mod
    from metalsurfer.surface_prep.freeze import max_frozen_substrate_displacement

    # 1. Z-straddling slab unwraps without inflating c.
    straddled = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.5],
            [2.5, 0.0, 2.5],
            [0.0, 2.5, 18.5],
            [2.5, 2.5, 19.5],
        ],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, True],
    )
    aligned = surf_mod.ensure_slab_z_alignment(straddled, min_top_vacuum=10.0)
    z = aligned.get_positions()[:, 2]
    assert float(z.min()) == pytest.approx(0.0, abs=1e-9)
    assert float(z.max() - z.min()) == pytest.approx(4.0, abs=1e-9)
    assert float(aligned.get_cell()[2, 2]) == pytest.approx(20.0, abs=1e-9)

    # 2. Frozen displacement uses MIC so periodic boundary wrap is zero displacement.
    ref = make_slab()
    ref.set_constraint(FixAtoms(indices=[0, 1]))
    wrapped = ref.copy()
    wrapped.set_pbc([True, True, True])
    wrapped.positions[0] += wrapped.get_cell()[0]
    wrapped.positions[1] += wrapped.get_cell()[2]
    assert max_frozen_substrate_displacement(wrapped, ref) == pytest.approx(
        0.0, abs=1e-9
    )

    # 3. _warn_missing_fixatoms logs a warning when no FixAtoms constraint is attached.
    unconstrained = make_slab()
    unconstrained.set_constraint()
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        surf_mod._warn_missing_fixatoms(unconstrained)
    assert "no FixAtoms constraints" in caplog.text

    # 4. _minimum_repeats rejects degenerate porous and collinear 2D cells.
    with pytest.raises(GeometryValidationError, match="degenerate"):
        surf_mod._minimum_repeats(np.zeros((3, 3)), 3.0, 6.0, "porous")
    collinear = np.array(
        [[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 15.0]], dtype=float
    )
    with pytest.raises(GeometryValidationError, match="degenerate"):
        surf_mod._minimum_repeats(collinear, 3.0, 6.0, "slab")

    # 5. log_substrate_freeze_policy reports both min and max for out-of-range FixAtoms.
    from metalsurfer.surface_prep.freeze import log_substrate_freeze_policy

    bad_freeze = make_slab()
    bad_freeze.set_constraint(FixAtoms(indices=[-1, 0, 99]))
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep.freeze"):
        caplog.clear()
        log_substrate_freeze_policy(bad_freeze)
    assert "range [-1, 99]" in caplog.text


def test_prepare_substrate_validates_inputs_before_loading_mlip(monkeypatch, tmp_path):
    """Invalid slab or missing slab_file fails before setup_single_model runs."""
    import metalsurfer.optimization as opt_mod

    monkeypatch.setattr(
        opt_mod,
        "setup_single_model",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("setup_single_model must not run before input validation")
        ),
    )
    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="ionic_only")
    with pytest.raises(TypeError):
        prepare_substrate(slab="not_atoms", material_type="slab", config=cfg)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        prepare_substrate(
            slab_file=tmp_path / "missing.xyz", material_type="slab", config=cfg
        )


def test_prepare_substrate_rejects_invalid_option_combos_before_mlip(monkeypatch):
    """Invalid enforce_top_layer_fraction and freeze combos fail fast before MLIP load."""
    import metalsurfer.optimization as opt_mod

    monkeypatch.setattr(
        opt_mod,
        "setup_single_model",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("setup_single_model must not run on invalid options")
        ),
    )
    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="ionic_only")
    slab = make_slab()

    for extra, match in (
        ({"enforce_top_layer_fraction": True}, "enforce_top_layer_fraction"),
        (
            {"freeze_symbols": ["Cu"], "relax_top_layer": True},
            "Cannot combine freeze_symbols with relax_top_layer=True",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            prepare_substrate(slab=slab, material_type="slab", config=cfg, **extra)


@pytest.mark.parametrize("vac", [0.5, 1.0])
@pytest.mark.parametrize("pbc_z", [False, True])
def test_ensure_slab_z_alignment_does_not_scramble_thin_vacuum_slabs(
    vac: float, pbc_z: bool
):
    """Thin-vacuum slabs must not wrap across bulk interlayer spacing."""
    from ase.build import fcc111

    from metalsurfer.surface_prep import _surfaces as surf_mod

    slab = fcc111("Cu", size=(2, 2, 4), vacuum=vac)
    slab.set_pbc([True, True, pbc_z])
    orig_z = slab.get_positions()[:, 2]
    orig_span = float(np.max(orig_z) - np.min(orig_z))

    aligned = surf_mod.ensure_slab_z_alignment(slab, min_top_vacuum=10.0)
    z = aligned.get_positions()[:, 2]
    assert float(z.min()) == pytest.approx(0.0, abs=1e-9)
    assert float(z.max() - z.min()) == pytest.approx(orig_span, abs=1e-9)
    assert np.allclose(z, orig_z - float(np.min(orig_z)), atol=1e-9)


def test_ensure_slab_z_alignment_never_wraps_nonperiodic_c():
    """A pbc=[True, True, False] slab must never be wrapped modulo c."""
    from ase import Atoms

    from metalsurfer.surface_prep import _surfaces as surf_mod

    nonperiodic = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.5],
            [2.5, 0.0, 2.5],
            [0.0, 2.5, 18.5],
            [2.5, 2.5, 19.5],
        ],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, False],
    )
    aligned = surf_mod.ensure_slab_z_alignment(nonperiodic, min_top_vacuum=10.0)
    z = aligned.get_positions()[:, 2]
    assert float(z.min()) == pytest.approx(0.0, abs=1e-9)
    assert float(z.max() - z.min()) == pytest.approx(19.0, abs=1e-9)


def test_prepare_substrate_termination_index_forwarding_and_validation(monkeypatch):
    """prepare_substrate forwards termination_index and rejects invalid values."""
    shared, _ = _patch_prepare_substrate(monkeypatch)
    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="none")

    prepare_substrate(
        bulk_id="mp-33",
        termination_index=2,
        material_type="slab",
        config=cfg,
    )
    assert shared["create_kwargs"]["termination_index"] == 2

    for bad_idx in (-1, True):
        with pytest.raises(ValueError, match="termination_index.*non-negative integer"):
            prepare_substrate(
                bulk_id="mp-33",
                termination_index=bad_idx,  # type: ignore[arg-type]
                material_type="slab",
                config=cfg,
            )
    with pytest.raises(ValueError, match="termination_index.*can only be used with"):
        prepare_substrate(
            slab=make_slab(),
            termination_index=1,
            material_type="slab",
            config=cfg,
        )


def test_resize_substrate_for_molecule_rejects_invalid_type():
    """Invalid non-Substrate/non-Atoms input raises TypeError instead of AttributeError."""
    from metalsurfer.surface_prep.prep import resize_substrate_for_molecule

    with pytest.raises(TypeError, match="Substrate"):
        resize_substrate_for_molecule(
            object(),  # type: ignore[arg-type]
            "O",
            config=AdsorptionConfig(),
        )


def test_finalize_substrate_adds_fixatoms_while_preserving_non_fixatoms_constraint():
    """A substrate with only a non-FixAtoms constraint receives default FixAtoms and keeps it."""
    from ase.constraints import FixAtoms, FixedLine

    from metalsurfer.surface_prep import (
        finalize_substrate,
        frozen_indices_from_constraints,
    )

    slab = make_slab(symbol="Cu", nx=2, ny=2, n_layers=3)
    line_constraint = FixedLine(0, direction=[0.0, 0.0, 1.0])
    slab.set_constraint(line_constraint)

    finalized = finalize_substrate(
        slab,
        AdsorptionConfig(slab_relaxation_mode="none"),
        material_type="slab",
        align=False,
    )
    assert any(isinstance(c, FixedLine) for c in finalized.atoms.constraints)
    assert any(isinstance(c, FixAtoms) for c in finalized.atoms.constraints)
    assert frozen_indices_from_constraints(finalized.atoms) == list(
        range(len(finalized.atoms))
    )


def test_prepare_substrate_alloy_and_adatoms_writes_single_combined_artifact(
    monkeypatch, tmp_path
):
    """Combining alloy + adatoms writes one combined finalized artifact and no stale files."""
    from ase.build import fcc111

    monkeypatch.setattr(
        "metalsurfer.optimization.setup_single_model",
        lambda *_a, **_k: (StubCalculator(energy=-10.0), None),
    )

    cfg = AdsorptionConfig(
        device="cpu",
        slab_relaxation_mode="none",
        write_vasp_inputs=True,
        seed=0,
    )

    # 1. Loaded slab without alloy/adatoms writes no reference artifacts.
    clean_dir = tmp_path / "clean_loaded"
    base = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    prepare_substrate(
        slab=base,
        material_type="slab",
        results_dir=str(clean_dir),
        config=cfg,
    )
    assert not clean_dir.exists()

    # 2. Combined alloy + adatoms writes a single combined finalized artifact.
    combo_dir = tmp_path / "combo"
    finalized = prepare_substrate(
        slab=base,
        alloy_host="Cu",
        alloy_guest="Ru",
        alloy_fraction=0.25,
        adatom_symbol="O",
        adatom_coverage=0.25,
        material_type="slab",
        results_dir=str(combo_dir),
        config=cfg,
    )

    expected_stem = "clean_Cu_Ru_25_slab_O25"
    xyz_files = sorted(p.name for p in combo_dir.glob("*.xyz"))
    poscar_files = sorted(p.name for p in combo_dir.glob("*_POSCAR"))
    assert xyz_files == [f"{expected_stem}.xyz"]
    assert poscar_files == [f"{expected_stem}_POSCAR"]

    saved_atoms = ase.io.read(str(combo_dir / f"{expected_stem}.xyz"))
    assert saved_atoms.get_chemical_symbols() == finalized.atoms.get_chemical_symbols()
    np.testing.assert_allclose(
        saved_atoms.get_positions(), finalized.atoms.get_positions(), atol=1e-6
    )


def test_prepare_substrate_slab_file_edge_errors_and_coerce_substrate(
    monkeypatch, tmp_path
):
    """Cover empty slab_file, non-Atoms ase.io.read return, and coerce_substrate errors."""
    from metalsurfer.surface_prep._surfaces import coerce_substrate

    cfg = AdsorptionConfig(device="cpu", slab_relaxation_mode="none")
    dummy_file = tmp_path / "dummy.xyz"
    ase.io.write(str(dummy_file), make_slab())

    for read_result, exc_cls, match in (
        ([], ValueError, "empty file"),
        ("not-an-atoms-object", TypeError, "did not yield ASE Atoms"),
    ):
        monkeypatch.setattr(ase.io, "read", lambda *_a, _r=read_result, **_k: _r)
        with pytest.raises(exc_cls, match=match):
            prepare_substrate(
                slab_file=str(dummy_file),
                material_type="slab",
                config=cfg,
            )

    sub = make_substrate()
    with pytest.raises(ValueError, match="does not match"):
        coerce_substrate(sub, material_type="porous")
    with pytest.raises(ValueError, match="material_type is required"):
        coerce_substrate(make_slab(), material_type=None)
    with pytest.raises(TypeError, match="substrate must be a Substrate or ase.Atoms"):
        coerce_substrate("invalid", material_type="slab")  # type: ignore[arg-type]
