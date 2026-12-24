"""Tests for workflow reference-energy helpers (calculate_reference_energies)."""

import logging

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import OptimizationError
from metalsurfer.models import ReferenceEnergies
from metalsurfer.surface_prep import Substrate
from metalsurfer.workflow import reference
from tests.conftest import make_slab, mock_calculator


def _make_atoms(n: int = 3) -> Atoms:
    return Atoms(
        symbols=["O"] + ["H"] * (n - 1) if n > 1 else ["O"],
        positions=np.zeros((n, 3)),
    )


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
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        confs = [_make_atoms(), _make_atoms()]
        # (atoms, energy) tuples; the lowest energy must win.
        opt_results = [(_make_atoms(), -5.0), (_make_atoms(), -8.0)]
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

    def test_non_finite_slab_energy_raises(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=float("nan"), n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch)

        with pytest.raises(OptimizationError, match="not finite"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(),
            )

    def test_zero_slab_energy_raises(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=1e-7, n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch)

        with pytest.raises(OptimizationError, match="effectively zero"):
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
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=1e-6, n_atoms=len(slab.atoms))
        confs = [_make_atoms()]
        _patch_reference_helpers(
            monkeypatch,
            conformers=(confs, [0.0]),
            opt_results=[(_make_atoms(), -5.0)],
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

    def test_zero_exact_slab_energy_raises(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=0.0, n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch)
        with pytest.raises(OptimizationError, match="effectively zero"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(),
            )

    def test_inf_slab_energy_raises(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=float("inf"), n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch)
        with pytest.raises(OptimizationError, match="not finite"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(),
            )

    def test_empty_slab_n_atoms_zero_path(self, monkeypatch):
        """Calculator with n_atoms=0 still goes through energy gates on returned energy."""
        empty = Substrate(Atoms(), material_type="slab")
        calc = mock_calculator(energy=-1.0, n_atoms=0)
        confs = [_make_atoms()]
        _patch_reference_helpers(
            monkeypatch,
            conformers=(confs, [0.0]),
            opt_results=[(_make_atoms(), -5.0)],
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

    def test_conformer_failure_raises_when_strict(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        # create_conformers_from_smiles returns None.
        _patch_reference_helpers(monkeypatch, conformers=None)

        with pytest.raises(RuntimeError, match="Could not create water from SMILES"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(fail_on_conformer_failure=True),
            )

    def test_conformer_failure_omits_molecule_when_lenient(self, monkeypatch, caplog):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        _patch_reference_helpers(monkeypatch, conformers=None)

        with caplog.at_level(logging.WARNING):
            ref = reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(fail_on_conformer_failure=False),
            )
        assert ref.slab_energy == -100.0
        assert "water" not in ref.molecule_energies
        assert any(
            "Could not create water from SMILES" in rec.getMessage()
            for rec in caplog.records
        )

    def test_empty_optimization_results_raises_when_strict(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        confs = [_make_atoms()]
        # create_conformers succeeds, but optimize returns no results.
        _patch_reference_helpers(monkeypatch, conformers=(confs, [0.0]), opt_results=[])

        with pytest.raises(OptimizationError, match="any conformers"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(fail_on_conformer_failure=True),
            )

    def test_empty_optimization_results_omits_molecule_when_lenient(
        self, monkeypatch, caplog
    ):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        confs = [_make_atoms()]
        _patch_reference_helpers(monkeypatch, conformers=(confs, [0.0]), opt_results=[])

        with caplog.at_level(logging.WARNING):
            ref = reference.calculate_reference_energies(
                slab,
                calc,
                ["water"],
                ["O"],
                ts_model=object(),
                config=AdsorptionConfig(fail_on_conformer_failure=False),
            )
        assert ref.slab_energy == -100.0
        assert "water" not in ref.molecule_energies
        assert any(
            rec.levelno == logging.WARNING
            and "Failed to optimise any conformers for water" in rec.getMessage()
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


def test_predictor_atom_refs_follow_sum_model_child():
    refs = {"oc20": [0.0, -1.0]}

    class _Sum:
        predictor = None
        models = [_StubModel(refs)]

    assert reference._predictor_atom_refs(_Sum(), object()) is refs


class TestSingleAtomUmaRefs:
    def test_uses_atom_refs_and_skips_optimize(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        opt_calls: list[int] = []
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_make_atoms(1)], [0.0]),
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

    def test_missing_refs_skip_optimize_and_omit(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        opt_calls: list[int] = []
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_make_atoms(1)], [0.0]),
            opt_results=[],
        )
        monkeypatch.setattr(
            reference,
            "optimize_isolated_molecules_batched",
            lambda *_a, **_k: opt_calls.append(1) or [],
        )
        result = reference.calculate_reference_energies(
            slab,
            calc,
            ["oxygen"],
            ["[O]"],
            ts_model=object(),
            config=AdsorptionConfig(fail_on_conformer_failure=False),
        )
        assert opt_calls == []
        assert "oxygen" not in result.molecule_energies
        assert "oxygen" not in result.conformer_packs

    def test_missing_refs_raise_when_strict(self, monkeypatch):
        slab = Substrate(make_slab(), material_type="slab")
        calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_make_atoms(1)], [0.0]),
            opt_results=[],
        )
        with pytest.raises(OptimizationError, match="isolated-atom"):
            reference.calculate_reference_energies(
                slab,
                calc,
                ["oxygen"],
                ["[O]"],
                ts_model=object(),
                config=AdsorptionConfig(fail_on_missing_reference=True),
            )

    def test_single_atom_non_uma_calculator_falls_back_to_calculator_energy(
        self, monkeypatch
    ):
        slab = Substrate(make_slab(), material_type="slab")
        slab_calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
        energies_by_len = {len(slab.atoms): -100.0, 1: -1.75}

        def _fake_energy(atoms=None, **_kwargs):
            return energies_by_len[len(atoms)] if atoms is not None else -1.75

        slab_calc.get_potential_energy.side_effect = _fake_energy
        _patch_reference_helpers(
            monkeypatch,
            conformers=([_make_atoms(1)], [0.0]),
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
    slab = Substrate(make_slab(), material_type="slab")
    calc = mock_calculator(energy=-100.0, n_atoms=len(slab.atoms))
    confs = [_make_atoms(), _make_atoms()]
    # Return 1 item for 2 conformers -> length mismatch warning.
    _patch_reference_helpers(
        monkeypatch,
        conformers=(confs, [0.0, 0.0]),
        opt_results=[(_make_atoms(), -5.0)],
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
    assert "water" not in ref.molecule_energies
    assert any("mismatched batch" in rec.getMessage() for rec in caplog.records)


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

    sub = Substrate(make_slab(), material_type="slab")
    calc = _StubCalc()
    bad_conf = _make_atoms(3)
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
        lambda *_a, **_k: ([_make_atoms(1)], [0.0]),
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
