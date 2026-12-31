"""Tests for workflow reference-energy helpers (calculate_reference_energies)."""

import logging

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import OptimizationError
from metalsurfer.models import ReferenceEnergies
from metalsurfer.workflow import reference
from tests.conftest import StubCalculator, make_substrate, make_water, mock_calculator


def _single_o() -> Atoms:
    return Atoms("O", positions=[[0.0, 0.0, 0.0]])


def _patch_reference_helpers(
    monkeypatch,
    *,
    conformers=None,
    opt_results=None,
    cache_calls=None,
):
    """Monkeypatch the three MLIP-backed helpers used by calculate_reference_energies."""

    def _fake_create_smiles(*_args, **_kwargs):
        return conformers

    def _fake_optimize(*_args, **_kwargs):
        return opt_results if opt_results is not None else []

    def _fake_clear(*_args, **_kwargs):
        if cache_calls is not None:
            cache_calls.append(_kwargs)

    monkeypatch.setattr(reference, "create_conformers_from_smiles", _fake_create_smiles)
    monkeypatch.setattr(
        reference, "optimize_isolated_molecules_batched", _fake_optimize
    )
    monkeypatch.setattr(reference, "clear_autobatcher_cache", _fake_clear)


class TestCalculateReferenceEnergies:
    def test_happy_path_returns_lowest_conformer_energy(self, monkeypatch):
        slab = make_substrate()
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        confs = [make_water(), make_water()]
        # (atoms, energy) tuples; the lowest energy must win.
        opt_results = [(make_water(), -5.0), (make_water(), -8.0)]
        cache_calls: list[dict] = []
        _patch_reference_helpers(
            monkeypatch,
            conformers=(confs, [0.0, 0.0]),
            opt_results=opt_results,
            cache_calls=cache_calls,
        )

        ref = reference.calculate_reference_energies(
            slab,
            calc,
            ["water"],
            ["O"],
            ts_model=object(),
            config=AdsorptionConfig(),
        )

        assert isinstance(ref, ReferenceEnergies)
        assert ref.slab_energy == -100.0
        # Best conformer selection, not just presence.
        assert ref.molecule_energies == {"water": -8.0}
        # clear_autobatcher_cache(drain_cuda=True) called exactly once.
        assert len(cache_calls) == 1
        assert cache_calls[0].get("drain_cuda") is True

    @pytest.mark.parametrize(
        ("energy", "match"),
        [
            (float("nan"), "not finite"),
            (float("inf"), "not finite"),
            (1e-7, "effectively zero"),
            (0.0, "effectively zero"),
        ],
    )
    def test_invalid_slab_energy_raises(self, monkeypatch, energy, match):
        slab = make_substrate()
        calc = mock_calculator(energy=energy, n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch)

        with pytest.raises(OptimizationError, match=match):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(),
            )

    def test_boundary_slab_energy_1e_6_accepted(self, monkeypatch):
        """abs(E) == 1e-6 is the reject threshold; equal is accepted (strict <)."""
        slab = make_substrate()
        calc = mock_calculator(energy=1e-6, n_atoms=len(slab.atoms))
        confs = [make_water()]
        _patch_reference_helpers(
            monkeypatch,
            conformers=(confs, [0.0]),
            opt_results=[(make_water(), -5.0)],
        )
        ref = reference.calculate_reference_energies(
            slab,
            calc,
            ["water"],
            ["O"],
            ts_model=object(),
            config=AdsorptionConfig(),
        )
        assert ref.slab_energy == pytest.approx(1e-6)

    def test_empty_slab_n_atoms_zero_path(self, monkeypatch):
        """Calculator with n_atoms=0 still goes through energy gates on returned energy."""
        empty = make_substrate(Atoms())
        calc = mock_calculator(energy=-1.0, n_atoms=0)
        confs = [make_water()]
        _patch_reference_helpers(
            monkeypatch,
            conformers=(confs, [0.0]),
            opt_results=[(make_water(), -5.0)],
        )
        ref = reference.calculate_reference_energies(
            empty,
            calc,
            ["water"],
            ["O"],
            ts_model=object(),
            config=AdsorptionConfig(),
        )
        assert ref.slab_energy == pytest.approx(-1.0)
        assert ref.molecule_energies == {"water": -5.0}

    @pytest.mark.parametrize(
        ("conformers", "opt_results", "strict", "match_msg"),
        [
            (None, None, True, "Could not create water from SMILES"),
            (None, None, False, "Could not create water from SMILES"),
            ("valid", [None], True, "any conformers"),
            ("valid", [None], False, "Failed to optimise any conformers for water"),
        ],
        ids=["conformer_strict", "conformer_lenient", "opt_strict", "opt_lenient"],
    )
    def test_failure_modes_strict_and_lenient(
        self, monkeypatch, caplog, conformers, opt_results, strict, match_msg
    ):
        slab = make_substrate()
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        conf_arg = ([make_water()], [0.0]) if conformers == "valid" else None
        kwargs: dict = {"conformers": conf_arg}
        if opt_results is not None:
            kwargs["opt_results"] = opt_results
        _patch_reference_helpers(monkeypatch, **kwargs)
        cfg = AdsorptionConfig(fail_on_conformer_failure=strict)
        if strict:
            with pytest.raises(OptimizationError, match=match_msg):
                reference.calculate_reference_energies(
                    slab, calc, ["water"], ["O"], ts_model=object(), config=cfg
                )
        else:
            with caplog.at_level(logging.WARNING):
                ref = reference.calculate_reference_energies(
                    slab, calc, ["water"], ["O"], ts_model=object(), config=cfg
                )
            assert ref.slab_energy == -100.0
            assert "water" not in ref.molecule_energies
            assert any(
                rec.levelno == logging.WARNING and match_msg in rec.getMessage()
                for rec in caplog.records
            )


class _StubPredictor:
    def __init__(self, atom_refs: dict):
        self.atom_refs = atom_refs


class _StubModel:
    def __init__(self, atom_refs: dict):
        self.predictor = _StubPredictor(atom_refs)


def test_lookup_atom_ref_list_nested_alias_and_miss():
    oc20 = {"oc20": [0.0, -0.16, 0.03]}
    assert reference._lookup_atom_ref(oc20, "oc20", 1) == pytest.approx(-0.16)
    assert reference._lookup_atom_ref(oc20, "oc25", 1) == pytest.approx(-0.16)
    assert reference._lookup_atom_ref(
        {"oc20_elem_refs": [0.0, -0.16]}, "oc20_elem_refs", 1
    ) == pytest.approx(-0.16)
    omol = {"omol": {1: {0: -13.4, 1: -12.0}}}
    assert reference._lookup_atom_ref(omol, "omol", 1, 0) == pytest.approx(-13.4)
    assert reference._lookup_atom_ref(omol, "omol", 1, 1) == pytest.approx(-12.0)
    assert reference._lookup_atom_ref(None, "oc20", 1) is None
    assert reference._lookup_atom_ref(oc20, "oc20", 8) is None
    assert reference._lookup_atom_ref({}, "omat", 1) is None

    bad_refs = {
        "oc20": {
            8: "not_a_number",
            6: float("nan"),
            1: float("inf"),
            7: -3.25,
        }
    }
    assert reference._lookup_atom_ref(bad_refs, "oc20", 8) is None
    assert reference._lookup_atom_ref(bad_refs, "oc20", 6) is None
    assert reference._lookup_atom_ref(bad_refs, "oc20", 1) is None
    assert reference._lookup_atom_ref(bad_refs, "oc20", 7) == pytest.approx(-3.25)


def test_predictor_atom_refs_follow_sum_model_child():
    refs = {"oc20": [0.0, -1.0]}

    class _Sum:
        predictor = None
        models = [_StubModel(refs)]

    assert reference._resolve_fairchem_atom_refs(_Sum(), object())[0] is refs


class TestSingleAtomUmaRefs:
    def test_uses_atom_refs_and_skips_optimize(self, monkeypatch):
        slab = make_substrate()
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        opt_calls: list[int] = []
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_single_o()], [0.0]),
            opt_results=[],
        )
        monkeypatch.setattr(
            reference,
            "optimize_isolated_molecules_batched",
            lambda *_a, **_k: opt_calls.append(1) or [],
        )
        skin = -7.2
        refs = {"oc20": [0.0] * 8 + [skin]}
        result = reference.calculate_reference_energies(
            slab,
            calc,
            ["oxygen"],
            ["[O]"],
            ts_model=_StubModel(refs),
            config=AdsorptionConfig(),
        )
        assert opt_calls == []
        assert result.molecule_energies["oxygen"] == pytest.approx(skin)
        assert result.conformer_packs["oxygen"][1] == [pytest.approx(skin)]

    @pytest.mark.parametrize(
        "strict",
        [False, True],
        ids=["lenient_omits", "strict_raises"],
    )
    def test_missing_refs_skip_optimize_or_raise(self, monkeypatch, strict):
        slab = make_substrate()
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        opt_calls: list[int] = []
        _patch_reference_helpers(
            monkeypatch, conformers=([_single_o()], [0.0]), opt_results=[]
        )
        monkeypatch.setattr(
            reference,
            "optimize_isolated_molecules_batched",
            lambda *_a, **_k: opt_calls.append(1) or [],
        )
        cfg = AdsorptionConfig(
            fail_on_conformer_failure=strict,
            fail_on_missing_reference=strict,
        )
        if strict:
            with pytest.raises(OptimizationError, match="isolated-atom"):
                reference.calculate_reference_energies(
                    slab, calc, ["oxygen"], ["[O]"], ts_model=object(), config=cfg
                )
        else:
            result = reference.calculate_reference_energies(
                slab, calc, ["oxygen"], ["[O]"], ts_model=object(), config=cfg
            )
            assert opt_calls == []
            assert "oxygen" not in result.molecule_energies
            assert "oxygen" not in result.conformer_packs

    def test_single_atom_non_uma_calculator_falls_back_to_calculator_energy(
        self, monkeypatch
    ):
        slab = make_substrate()
        slab_calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        energies_by_len = {len(slab.atoms): -100.0, 1: -1.75}

        def _fake_energy(atoms=None, **_kwargs):
            return energies_by_len[len(atoms)] if atoms is not None else -1.75

        slab_calc.get_potential_energy.side_effect = _fake_energy
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_single_o()], [0.0]),
            opt_results=[],
        )
        result = reference.calculate_reference_energies(
            slab,
            slab_calc,
            ["oxygen"],
            ["[O]"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_missing_reference=True),
        )
        assert result.molecule_energies["oxygen"] == pytest.approx(-1.75)
        assert result.conformer_packs["oxygen"][1] == [pytest.approx(-1.75)]


def test_batched_opt_length_mismatch_logs_warning(monkeypatch, caplog):
    slab = make_substrate()
    calc = StubCalculator(energy_fn=lambda a: -5.5 if len(a) == 3 else -100.0)
    confs = [make_water(), make_water()]
    # Return 1 item for 2 conformers -> length mismatch triggers ASE fallback.
    _patch_reference_helpers(
        monkeypatch,
        conformers=(confs, [0.0, 0.0]),
        opt_results=[(make_water(), -5.0)],
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.workflow.reference"):
        ref = reference.calculate_reference_energies(
            slab,
            calc,
            ["water"],
            ["O"],
            ts_model=object(),
            config=AdsorptionConfig(fail_on_conformer_failure=False),
        )
    assert ref.molecule_energies["water"] == pytest.approx(-5.5)
    assert any("mismatched batch" in rec.getMessage() for rec in caplog.records)


def test_shared_smiles_molecules_get_independent_conformer_atoms_copies(monkeypatch):
    slab = make_substrate()
    calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
    water = make_water()
    _patch_reference_helpers(
        monkeypatch,
        conformers=([water], [0.0]),
        opt_results=[(water.copy(), -7.5)],
    )
    ref = reference.calculate_reference_energies(
        slab,
        calc,
        ["water_a", "water_b"],
        ["O", "O"],
        ts_model=object(),
        config=AdsorptionConfig(),
    )
    atoms_a = ref.conformer_packs["water_a"][0][0]
    atoms_b = ref.conformer_packs["water_b"][0][0]
    assert atoms_a is not atoms_b
    orig_b = atoms_b.get_positions().copy()
    atoms_a.positions[0, 0] += 10.0
    np.testing.assert_allclose(atoms_b.get_positions(), orig_b)


def test_reference_filters_non_finite_coords_and_reports_single_atom_calc_error(
    monkeypatch,
):
    from ase.calculators.calculator import Calculator

    class _StubCalc(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            super().calculate(atoms, properties, system_changes)
            if atoms is not None and len(atoms) == 1:
                raise RuntimeError("boom_calc")
            self.results = {"energy": -50.0}

    sub = make_substrate()
    calc = _StubCalc()
    bad_conf = make_water()
    bad_pos = bad_conf.get_positions()
    bad_pos[0, 0] = np.nan
    bad_conf.set_positions(bad_pos)

    monkeypatch.setattr(
        "metalsurfer.workflow.reference.create_conformers_from_smiles",
        lambda *_a, **_k: ([bad_conf], [-10.0]),
    )
    with pytest.raises(OptimizationError, match="Failed to optimise"):
        reference.calculate_reference_energies(
            sub,
            calc,
            ["water"],
            ["O"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_conformer_failure=True),
        )

    monkeypatch.setattr(
        "metalsurfer.workflow.reference.create_conformers_from_smiles",
        lambda *_a, **_k: ([_single_o()], [0.0]),
    )
    with pytest.raises(OptimizationError, match="boom_calc"):
        reference.calculate_reference_energies(
            sub,
            calc,
            ["H"],
            ["[H]"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_conformer_failure=True),
        )

    # Non-TorchSim wrapper carrying FairChem _model without atom_refs must not call calc.
    class _WrappedFairChemCalc:
        def __init__(self):
            self._model = type("FairChemModel", (), {"predictor": object()})()

        def get_potential_energy(self, atoms=None):
            if atoms is not None and len(atoms) == 1:
                raise AssertionError("single-atom fallback must be blocked")
            return -100.0

    monkeypatch.setattr(
        reference,
        "fairchem_backbone",
        lambda obj: obj if obj is not None else None,
    )
    with pytest.raises(OptimizationError, match="No UMA isolated-atom energy"):
        reference.calculate_reference_energies(
            sub,
            _WrappedFairChemCalc(),
            ["H"],
            ["[H]"],
            ts_model=None,
            config=AdsorptionConfig(fail_on_missing_reference=True),
        )


def test_non_torchsim_ase_calculator_relaxes_and_deduplicates_conformers(monkeypatch):
    """When ts_model is None, multi-atom conformers relax via ASE and deduplicate."""
    from ase.calculators.calculator import Calculator

    class _HarmonicH2Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=()
        ):
            super().calculate(atoms, properties, system_changes)
            assert atoms is not None
            if len(atoms) != 2:
                self.results = {
                    "energy": -50.0,
                    "forces": np.zeros((len(atoms), 3), dtype=float),
                }
                return
            pos = atoms.get_positions()
            vec = pos[1] - pos[0]
            r = float(np.linalg.norm(vec))
            r0 = 0.74
            k = 10.0
            e = -6.0 + 0.5 * k * (r - r0) ** 2
            unit = vec / r if r > 0 else np.array([1.0, 0.0, 0.0])
            f1 = -k * (r - r0) * unit
            self.results = {"energy": e, "forces": np.vstack([-f1, f1])}

    h2_stretched = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]])
    h2_compressed = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.55, 0.0, 0.0]])
    monkeypatch.setattr(
        reference,
        "create_conformers_from_smiles",
        lambda *_a, **_k: ([h2_stretched, h2_compressed], [-4.9, -5.8]),
    )
    sub = make_substrate()
    ref = reference.calculate_reference_energies(
        sub,
        _HarmonicH2Calc(),
        ["h2"],
        ["[H][H]"],
        ts_model=None,
        config=AdsorptionConfig(fmax=0.01, reference_optimization_steps=50),
    )
    assert ref.molecule_energies["h2"] == pytest.approx(-6.0, abs=1e-4)
    confs, energies = ref.conformer_packs["h2"]
    # Both conformers relaxed to r0=0.74 A and collapsed into 1 unique conformer.
    assert len(confs) == 1
    assert len(energies) == 1
    assert energies[0] == pytest.approx(-6.0, abs=1e-4)
    relaxed_d = float(np.linalg.norm(confs[0].positions[1] - confs[0].positions[0]))
    assert relaxed_d == pytest.approx(0.74, abs=1e-2)
    assert confs[0].calc is None
