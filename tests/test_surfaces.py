"""Tests for surface creation, alloy substitution, and adatom deposition."""

import logging
import os
import sys
import types
from contextlib import contextmanager

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import GeometryValidationError, OptimizationError
from metalsurfer.io_results import _write_clean_xyz
from metalsurfer.placement import get_hollow_sites_for_adatoms
from metalsurfer.surface_prep import (
    Substrate,
    apply_surface_constraints,
    auto_resize_substrate_for_molecule,
    coerce_substrate,
    compute_minimum_supercell,
    create_slab_from_atoms,
    create_slab_from_bulk,
    deposit_adatoms,
    ensure_slab_z_alignment,
    substitute_alloy,
    validate_substrate,
)
from metalsurfer.surface_prep._surfaces import (
    DEFAULT_SLAB_TOP_VACUUM_ANG,
    _molecule_diameter,
    _perpendicular_heights_2d,
    _relax_slab_structure,
)

from .conftest import make_slab, make_water


@contextmanager
def _scratch(tmp_path):
    n = sum(1 for _ in tmp_path.iterdir()) + 1
    path = tmp_path / f"scratch-{n}"
    path.mkdir()
    yield str(path)


def _repeat_seeds(run, tmp_path, *seeds):
    with _scratch(tmp_path) as results_dir:
        return [run(seed, results_dir) for seed in seeds]


class _ModifierTestBase:
    """Shared contract for alloy substitution and adatom deposition tests.

    Subclasses supply the production-function invocation plus the comparison
    semantics that genuinely differ between the two modifiers.
    """

    _FRACTION_KWARG: str
    _DEFAULT_FRACTION = 0.0
    _OUTPUT_FRACTION = 0.5
    _PLAIN_FRACTION = 0.0
    _SAME_SEED = 123
    _OUTPUT_XYZ = ""
    _OUTPUT_POSCAR = ""

    def _make_substrate(self):
        raise NotImplementedError

    def _run(
        self,
        substrate,
        *,
        fraction=None,
        seed=None,
        config=None,
        results_dir=None,
        **kwargs,
    ):
        raise NotImplementedError

    def _default_config(self):
        return AdsorptionConfig()

    def _seeded_config(self, seed):
        return AdsorptionConfig(seed=seed)

    def _vasp_config(self):
        return AdsorptionConfig(write_vasp_inputs=True)

    def _seeded_run(self, seed, results_dir):
        return self._run(
            self._make_substrate(),
            seed=seed,
            config=self._default_config(),
            results_dir=results_dir,
        )

    def _assert_equivalent(self, r1, r2):
        raise NotImplementedError

    def _assert_different(self, r1, r2):
        raise NotImplementedError

    def _assert_plain_atoms_result(self, result, n_before):
        raise NotImplementedError

    def test_deterministic_with_same_seed(self, tmp_path):
        r1, r2 = _repeat_seeds(
            self._seeded_run, tmp_path, self._SAME_SEED, self._SAME_SEED
        )
        self._assert_equivalent(r1, r2)

    def test_different_seed_differs(self, tmp_path):
        r1, r2 = _repeat_seeds(self._seeded_run, tmp_path, 1, 999)
        self._assert_different(r1, r2)

    def test_uses_config_seed_by_default(self, tmp_path):
        slab1 = self._make_substrate()
        slab2 = self._make_substrate()
        cfg = self._seeded_config(77)
        with _scratch(tmp_path) as tmpdir:
            r1 = self._run(slab1, config=cfg, results_dir=tmpdir)
            r2 = self._run(
                slab2, seed=77, config=self._default_config(), results_dir=tmpdir
            )
        self._assert_equivalent(r1, r2)

    def test_writes_output_files(self, tmp_path):
        slab = self._make_substrate()
        with _scratch(tmp_path) as tmpdir:
            self._run(
                slab,
                fraction=self._OUTPUT_FRACTION,
                config=self._default_config(),
                results_dir=tmpdir,
            )
            assert os.path.exists(os.path.join(tmpdir, self._OUTPUT_XYZ))
            assert not os.path.exists(os.path.join(tmpdir, self._OUTPUT_POSCAR))

    def test_writes_poscar_when_enabled(self, tmp_path):
        slab = self._make_substrate()
        with _scratch(tmp_path) as tmpdir:
            self._run(
                slab,
                fraction=self._OUTPUT_FRACTION,
                config=self._vasp_config(),
                results_dir=tmpdir,
            )
            assert os.path.exists(os.path.join(tmpdir, self._OUTPUT_POSCAR))

    @pytest.mark.parametrize("bad_fraction", [-0.1, 1.01, -1.0, 2.0])
    def test_out_of_range_fraction_raises(self, bad_fraction):
        slab = self._make_substrate()
        with pytest.raises(
            ValueError,
            match=f"{self._FRACTION_KWARG} must be between 0 and 1",
        ):
            self._run(slab, fraction=bad_fraction, config=AdsorptionConfig())

    def test_accepts_plain_atoms_input(self, tmp_path):
        atoms = self._make_substrate().atoms
        n_before = len(atoms)
        with _scratch(tmp_path) as tmpdir:
            result = self._run(
                atoms,
                fraction=self._PLAIN_FRACTION,
                seed=42,
                config=self._default_config(),
                results_dir=tmpdir,
                material_type="slab",
            )
        assert isinstance(result, Substrate)
        self._assert_plain_atoms_result(result, n_before)


# ---------------------------------------------------------------------------
# Substrate
# ---------------------------------------------------------------------------


class TestSubstrate:
    def test_wraps_atoms(self):
        atoms = make_slab()
        sc = Substrate(atoms, material_type="slab")
        assert sc.atoms is atoms

    def test_create_slab_from_atoms_copies(self):
        atoms = make_slab()
        sc = create_slab_from_atoms(atoms, material_type="slab")
        assert isinstance(sc, Substrate)
        # should be a copy, not the same object
        assert sc.atoms is not atoms
        assert np.allclose(sc.atoms.get_positions(), atoms.get_positions())
        assert float(np.min(sc.atoms.get_positions()[:, 2])) == pytest.approx(0.0)


class TestSlabZAlignment:
    def test_ensure_slab_z_alignment_bottom_anchors_fcc111(self):
        centered = fcc111("Al", size=(2, 2, 2), vacuum=7.0)
        aligned = ensure_slab_z_alignment(centered)
        z_min = float(np.min(aligned.get_positions()[:, 2]))
        z_max = float(np.max(aligned.get_positions()[:, 2]))
        c_len = float(np.linalg.norm(aligned.get_cell()[2]))
        assert z_min == pytest.approx(0.0)
        assert c_len >= max(18.0, z_max + DEFAULT_SLAB_TOP_VACUUM_ANG)

    def test_coerce_substrate_is_pure_wrap(self):
        centered = fcc111("Al", size=(2, 2, 2), vacuum=7.0)
        z_min_before = float(np.min(centered.get_positions()[:, 2]))
        container = coerce_substrate(centered, material_type="slab")
        assert float(np.min(container.atoms.get_positions()[:, 2])) == pytest.approx(
            z_min_before
        )
        assert container.atoms is not centered

    def test_create_slab_from_atoms_aligns_when_requested(self):
        centered = fcc111("Al", size=(2, 2, 2), vacuum=7.0)
        container = create_slab_from_atoms(centered, material_type="slab", align=True)
        assert float(np.min(container.atoms.get_positions()[:, 2])) == pytest.approx(
            0.0
        )

    def test_create_slab_from_atoms_skips_alignment_when_disabled(self):
        centered = fcc111("Al", size=(2, 2, 2), vacuum=7.0)
        z_min_before = float(np.min(centered.get_positions()[:, 2]))
        container = create_slab_from_atoms(centered, material_type="slab", align=False)
        assert float(np.min(container.atoms.get_positions()[:, 2])) == pytest.approx(
            z_min_before
        )

    def test_ensure_slab_z_alignment_with_fixatoms_constraint(self):
        from ase.constraints import FixAtoms

        atoms = make_slab(n_layers=2)
        z_min_before = float(np.min(atoms.get_positions()[:, 2]))
        assert z_min_before == pytest.approx(0.0)
        atoms.set_positions(
            atoms.get_positions() + np.array([0.0, 0.0, 5.0]), apply_constraint=False
        )
        atoms.set_constraint(FixAtoms(indices=list(range(len(atoms)))))
        aligned = ensure_slab_z_alignment(atoms)
        assert float(np.min(aligned.get_positions()[:, 2])) == pytest.approx(0.0)

    def test_create_slab_from_bulk_applies_alignment(self, monkeypatch, tmp_path):
        core = types.ModuleType("fairchem.data.oc.core")

        class _FakeBulk:
            def __init__(self, bulk_src_id_from_db):
                self.bulk_src_id_from_db = bulk_src_id_from_db
                self.src_id = bulk_src_id_from_db

        class _FakeSlab:
            atoms: Atoms

            @staticmethod
            def from_bulk_get_specific_millers(bulk, specific_millers):
                _ = (bulk, specific_millers)
                atoms = fcc111("Al", size=(2, 2, 2), vacuum=8.0)
                slab = types.SimpleNamespace()
                slab.atoms = atoms
                return [slab]

        core.Bulk = _FakeBulk
        core.Slab = _FakeSlab
        monkeypatch.setitem(sys.modules, "fairchem", types.ModuleType("fairchem"))
        monkeypatch.setitem(
            sys.modules, "fairchem.data", types.ModuleType("fairchem.data")
        )
        monkeypatch.setitem(
            sys.modules, "fairchem.data.oc", types.ModuleType("fairchem.data.oc")
        )
        monkeypatch.setitem(sys.modules, "fairchem.data.oc.core", core)

        slab = create_slab_from_bulk(
            bulk_id="mp-33",
            miller_indices=(0, 0, 1),
            supercell=(1, 1, 1),
            results_dir=str(tmp_path),
            relaxation_mode="none",
            material_type="slab",
            config=AdsorptionConfig(),
        )
        assert float(np.min(slab.atoms.get_positions()[:, 2])) == pytest.approx(0.0)

    def test_create_slab_from_bulk_empty_candidates_raises(self, monkeypatch, tmp_path):
        core = types.ModuleType("fairchem.data.oc.core")

        class _FakeBulk:
            def __init__(self, bulk_src_id_from_db):
                self.bulk_src_id_from_db = bulk_src_id_from_db
                self.src_id = bulk_src_id_from_db

        class _FakeSlab:
            @staticmethod
            def from_bulk_get_specific_millers(bulk, specific_millers):
                _ = (bulk, specific_millers)
                return []

        core.Bulk = _FakeBulk
        core.Slab = _FakeSlab
        monkeypatch.setitem(sys.modules, "fairchem", types.ModuleType("fairchem"))
        monkeypatch.setitem(
            sys.modules, "fairchem.data", types.ModuleType("fairchem.data")
        )
        monkeypatch.setitem(
            sys.modules, "fairchem.data.oc", types.ModuleType("fairchem.data.oc")
        )
        monkeypatch.setitem(sys.modules, "fairchem.data.oc.core", core)

        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(GeometryValidationError, match="No slabs were generated"),
        ):
            create_slab_from_bulk(
                bulk_id="mp-23",
                miller_indices=(1, 1, 1),
                supercell=(1, 1, 1),
                results_dir=tmpdir,
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_create_slab_from_bulk_missing_src_id_raises(self, monkeypatch, tmp_path):
        """A bulk id absent from the FairChem database must fail loudly.

        FairChem falls back to a RANDOM bulk with only a warning when the src
        id is unknown; metalsurfer must not build a slab from the wrong
        material.
        """
        core = types.ModuleType("fairchem.data.oc.core")

        class _FakeBulk:
            def __init__(self, bulk_src_id_from_db):
                self.bulk_src_id_from_db = bulk_src_id_from_db
                self.src_id = "mp-999-random-fallback"

        class _FakeSlab:
            @staticmethod
            def from_bulk_get_specific_millers(bulk, specific_millers):
                _ = (bulk, specific_millers)
                raise AssertionError("must not be called after a src-id mismatch")

        core.Bulk = _FakeBulk
        core.Slab = _FakeSlab
        monkeypatch.setitem(sys.modules, "fairchem", types.ModuleType("fairchem"))
        monkeypatch.setitem(
            sys.modules, "fairchem.data", types.ModuleType("fairchem.data")
        )
        monkeypatch.setitem(
            sys.modules, "fairchem.data.oc", types.ModuleType("fairchem.data.oc")
        )
        monkeypatch.setitem(sys.modules, "fairchem.data.oc.core", core)

        with pytest.raises(GeometryValidationError, match="not found in the FairChem"):
            create_slab_from_bulk(
                bulk_id="mp-2657",
                miller_indices=(1, 1, 0),
                supercell=(1, 1, 1),
                results_dir=str(tmp_path),
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_create_slab_from_bulk_relaxation_requires_calculator(
        self, monkeypatch, tmp_path
    ):
        core = types.ModuleType("fairchem.data.oc.core")

        class _FakeBulk:
            def __init__(self, bulk_src_id_from_db):
                self.bulk_src_id_from_db = bulk_src_id_from_db
                self.src_id = bulk_src_id_from_db

        class _FakeSlabObj:
            def __init__(self):
                self.atoms = make_slab(symbol="Ru")

        class _FakeSlab:
            @staticmethod
            def from_bulk_get_specific_millers(bulk, specific_millers):
                _ = (bulk, specific_millers)
                return [_FakeSlabObj()]

        core.Bulk = _FakeBulk
        core.Slab = _FakeSlab
        monkeypatch.setitem(sys.modules, "fairchem", types.ModuleType("fairchem"))
        monkeypatch.setitem(
            sys.modules, "fairchem.data", types.ModuleType("fairchem.data")
        )
        monkeypatch.setitem(
            sys.modules, "fairchem.data.oc", types.ModuleType("fairchem.data.oc")
        )
        monkeypatch.setitem(sys.modules, "fairchem.data.oc.core", core)

        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(ValueError, match="requires a calculator"),
        ):
            create_slab_from_bulk(
                bulk_id="mp-23",
                miller_indices=(1, 1, 1),
                supercell=(1, 1, 1),
                results_dir=tmpdir,
                relaxation_mode="full",
                material_type="slab",
                config=AdsorptionConfig(),
            )


# ---------------------------------------------------------------------------
# substitute_alloy
# ---------------------------------------------------------------------------


class TestSubstituteAlloy(_ModifierTestBase):
    _FRACTION_KWARG = "guest_fraction"
    _DEFAULT_FRACTION = 0.33
    _OUTPUT_FRACTION = 0.5
    _PLAIN_FRACTION = 0.25
    _SAME_SEED = 123
    _OUTPUT_XYZ = "clean_Ru_Cu_50_slab.xyz"
    _OUTPUT_POSCAR = "clean_Ru_Cu_50_slab_POSCAR"

    def _make_substrate(self):
        return Substrate(make_slab(symbol="Ru"), material_type="slab")

    def _run(
        self,
        substrate,
        *,
        fraction=None,
        seed=None,
        config=None,
        results_dir=None,
        **kwargs,
    ):
        return substitute_alloy(
            substrate,
            "Ru",
            "Cu",
            guest_fraction=self._DEFAULT_FRACTION if fraction is None else fraction,
            seed=seed,
            config=config,
            results_dir=results_dir,
            **kwargs,
        )

    def _assert_equivalent(self, r1, r2):
        assert r1.atoms.get_chemical_symbols() == r2.atoms.get_chemical_symbols()

    def _assert_different(self, r1, r2):
        assert r1.atoms.get_chemical_symbols() != r2.atoms.get_chemical_symbols()

    def _assert_plain_atoms_result(self, result, _n_before):
        assert result.atoms.get_chemical_symbols().count("Cu") > 0

    def test_zero_fraction_returns_base(self, tmp_path):
        slab = self._make_substrate()
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.0,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        syms = result.atoms.get_chemical_symbols()
        assert all(s == "Ru" for s in syms)

    def test_full_replacement(self, tmp_path):
        slab = self._make_substrate()
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=1.0,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        syms = result.atoms.get_chemical_symbols()
        assert all(s == "Cu" for s in syms)

    def test_partial_replacement_count(self, tmp_path):
        slab = self._make_substrate()
        n_total = len(slab.atoms)
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.25,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        syms = result.atoms.get_chemical_symbols()
        n_cu = syms.count("Cu")
        expected = int(round(n_total * 0.25))
        assert n_cu == expected

    def test_no_host_atoms_raises(self, tmp_path):
        slab = Substrate(make_slab(symbol="Cu"), material_type="slab")
        # Trying to replace "Ru" atoms in a pure Cu slab → 0 replacements
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(ValueError, match="rounds to 0 replacements"),
        ):
            substitute_alloy(
                slab,
                "Ru",
                "Sn",
                guest_fraction=0.5,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )

    def test_zero_guest_fraction_returns_base(self, tmp_path):
        slab = Substrate(make_slab(symbol="Cu"), material_type="slab")
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Cu",
                "Sn",
                guest_fraction=0.0,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
            assert all(s == "Cu" for s in result.atoms.get_chemical_symbols())

    def test_propagates_optimization_error_without_rewrapping(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()

        def _failing_relax(*_args, **_kwargs):
            raise OptimizationError("inner relax boom")

        class _FakeCalculator:
            def get_potential_energy(self, atoms=None, force_consistent=False):
                _ = atoms, force_consistent
                return 0.0

        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_structure",
            _failing_relax,
        )
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(
                OptimizationError, match="^Optimization failed: inner relax boom$"
            ),
        ):
            substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relax=True,
                calculator=_FakeCalculator(),
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )

    def test_wraps_non_optimization_runtime_error(self, monkeypatch, tmp_path):
        slab = self._make_substrate()

        class _PostRelaxBrokenCalculator:
            def get_potential_energy(self, atoms=None, force_consistent=False):
                _ = atoms, force_consistent
                raise RuntimeError("energy readout failed")

        calc = _PostRelaxBrokenCalculator()

        def _ok_relax(atoms, calculator, *_args, **_kwargs):
            atoms.calc = calculator
            return atoms

        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_structure",
            _ok_relax,
        )
        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._consider_variant",
            lambda variant, calculator, best_energy, best_atoms, context, **_kwargs: (
                -1.0,
                variant.copy(),
                None,
            ),
        )
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(
                OptimizationError,
                match="Alloy slab relaxation failed: energy readout failed",
            ),
        ):
            substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relax=True,
                calculator=calc,
                n_variants=1,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )

    def test_ranking_preserves_batch_failure_cause(self, monkeypatch, tmp_path):
        slab = self._make_substrate()
        batch_err = RuntimeError("batch OOM")

        class _AlwaysFailCalc:
            def get_potential_energy(self, atoms=None, force_consistent=False):
                _ = atoms, force_consistent
                raise RuntimeError("variant energy failed")

            _model = object()

        def _failing_batch(*_args, **_kwargs):
            raise batch_err

        monkeypatch.setattr(
            "metalsurfer.optimization.batch_static",
            _failing_batch,
        )
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(GeometryValidationError, match="batch OOM") as exc_info,
        ):
            substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relax=False,
                calculator=_AlwaysFailCalc(),
                n_variants=2,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        assert exc_info.value.__cause__ is batch_err

    def test_ranking_falls_through_when_batch_energies_invalid(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()

        class _GoodCalc:
            def get_potential_energy(self, atoms=None, force_consistent=False):
                _ = atoms, force_consistent
                return -3.5

            _model = object()

        def _all_none_batch(variants, *_args, **_kwargs):
            return [(None, None) for _ in variants]

        monkeypatch.setattr(
            "metalsurfer.optimization.batch_static",
            _all_none_batch,
        )
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relax=False,
                calculator=_GoodCalc(),
                n_variants=2,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        assert result.atoms.get_chemical_symbols().count("Cu") > 0


# ---------------------------------------------------------------------------
# _relax_slab_structure constraint restoration
# ---------------------------------------------------------------------------


def test_relax_slab_structure_restores_caller_constraints():
    # Plan item 9: the relaxation must not leave the returned structure
    # unconstrained; the caller's FixAtoms must be restored (replacing any
    # constraint the relaxation mode installed).
    from ase.constraints import FixAtoms

    from metalsurfer.surface_prep import Substrate

    class _IdentityCalc:
        def get_potential_energy(self, atoms, **kwargs):
            return 0.0

        def get_forces(self, atoms, **kwargs):
            return np.zeros_like(atoms.get_positions())

    slab = Substrate(make_slab(nx=3, ny=3, n_layers=2), material_type="slab")
    n = len(slab.atoms)
    frozen = list(range(n))
    slab.atoms.set_constraint(FixAtoms(indices=frozen))
    assert list(slab.atoms.get_pbc()) == [True, True, False]

    relaxed = _relax_slab_structure(
        slab.atoms,
        _IdentityCalc(),
        mode="ionic_only",
        optimizer_name="fire",
        fmax=0.1,
        steps=1,
    )
    restored = [c for c in relaxed.constraints if isinstance(c, FixAtoms)]
    assert restored, "caller FixAtoms constraints were not restored"
    assert list(restored[0].index) == frozen
    # Calculator-legal PBC is used only during dyn.run; stored PBC stays slab-like.
    assert list(relaxed.get_pbc()) == [True, True, False]


def test_relax_slab_structure_propagates_dependency_missing():
    """DependencyMissingError from the optimizer must not become OptimizationError."""
    from metalsurfer.exceptions import DependencyMissingError

    class _DepCalc:
        def get_potential_energy(self, atoms, **kwargs):
            return 0.0

        def get_forces(self, atoms, **kwargs):
            raise DependencyMissingError("torch-sim", "TorchSimCalculator.calculate")

    slab = make_slab(nx=2, ny=2, n_layers=1)
    with pytest.raises(DependencyMissingError, match="TorchSimCalculator"):
        _relax_slab_structure(
            slab,
            _DepCalc(),
            mode="ionic_only",
            optimizer_name="fire",
            fmax=0.1,
            steps=1,
        )


# ---------------------------------------------------------------------------
# deposit_adatoms
# ---------------------------------------------------------------------------


class TestDepositAdatoms(_ModifierTestBase):
    _NO_RELAX_CFG = AdsorptionConfig(slab_relaxation_mode="none")
    _FRACTION_KWARG = "coverage_fraction"
    _DEFAULT_FRACTION = 0.3
    _OUTPUT_FRACTION = 0.2
    _PLAIN_FRACTION = 0.2
    _SAME_SEED = 42
    _OUTPUT_XYZ = "clean_slab_Sn20.xyz"
    _OUTPUT_POSCAR = "clean_slab_Sn20_POSCAR"

    def _make_substrate(self):
        return Substrate(make_slab(nx=4, ny=4, n_layers=3), material_type="slab")

    def _default_config(self):
        return self._NO_RELAX_CFG

    def _seeded_config(self, seed):
        return AdsorptionConfig(seed=seed, slab_relaxation_mode="none")

    def _vasp_config(self):
        return AdsorptionConfig(write_vasp_inputs=True, slab_relaxation_mode="none")

    def _run(
        self,
        substrate,
        *,
        fraction=None,
        seed=None,
        config=None,
        results_dir=None,
        **kwargs,
    ):
        return deposit_adatoms(
            substrate,
            "Sn",
            coverage_fraction=self._DEFAULT_FRACTION if fraction is None else fraction,
            seed=seed,
            config=config,
            results_dir=results_dir,
            **kwargs,
        )

    def _assert_equivalent(self, r1, r2):
        assert np.allclose(
            r1.atoms.get_positions(), r2.atoms.get_positions(), atol=1e-10
        )

    def _assert_different(self, r1, r2):
        n_sub = len(self._make_substrate().atoms)
        ads1 = r1.atoms.get_positions()[n_sub:]
        ads2 = r2.atoms.get_positions()[n_sub:]
        # Adatom positions should differ across seeds (site selection is random).
        # The adatom count can vary under the minimum-separation constraint, so
        # only treat identical *positions* (same shape and coordinates) as a bug.
        if ads1.shape == ads2.shape and np.allclose(ads1, ads2, atol=1e-6):
            pytest.fail("different seeds produced identical adatom placements")

    def _assert_plain_atoms_result(self, result, n_before):
        assert len(result.atoms) > n_before

    def test_adatoms_placed_above_surface(self, tmp_path):
        slab = self._make_substrate()
        z_max = float(np.max(slab.atoms.get_positions()[:, 2]))
        n_before = len(slab.atoms)
        with _scratch(tmp_path) as tmpdir:
            result = deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.2,
                config=self._NO_RELAX_CFG,
                results_dir=tmpdir,
            )
        assert len(result.atoms) > n_before
        new_positions = result.atoms.get_positions()[n_before:]
        assert all(z > z_max for z in new_positions[:, 2])

    def test_logs_without_energy_when_no_calculator(self, caplog, tmp_path):
        slab = self._make_substrate()
        with (
            _scratch(tmp_path) as tmpdir,
            caplog.at_level(logging.INFO, logger="metalsurfer.surface_prep._surfaces"),
        ):
            deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.2,
                config=self._NO_RELAX_CFG,
                results_dir=tmpdir,
            )
        messages = [r.getMessage() for r in caplog.records]
        assert any("without energy ranking" in m for m in messages)
        assert not any("E=inf" in m for m in messages)

    def test_too_few_top_atoms_raises(self, tmp_path):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        atoms.set_cell([5.0, 5.0, 10.0])
        atoms.set_pbc([True, True, True])
        slab = Substrate(atoms, material_type="slab")
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(
                GeometryValidationError, match="Cannot identify top surface layer"
            ),
        ):
            deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.5,
                config=self._NO_RELAX_CFG,
                results_dir=tmpdir,
            )

    def test_zero_coverage_applies_constraints_without_adatoms(self):
        slab = self._make_substrate()
        n_before = len(slab.atoms)
        syms_before = slab.atoms.get_chemical_symbols()
        result = deposit_adatoms(
            slab,
            "Sn",
            coverage_fraction=0.0,
            config=AdsorptionConfig(),
        )
        assert len(result.atoms) == n_before
        assert result.atoms.get_chemical_symbols() == syms_before
        assert result.finalized is False
        from ase.constraints import FixAtoms

        assert any(isinstance(c, FixAtoms) for c in result.atoms.constraints)

    def test_unknown_adatom_symbol_requires_explicit_separation(self, tmp_path):
        slab = self._make_substrate()
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(GeometryValidationError, match="Unknown covalent radius"),
        ):
            deposit_adatoms(
                slab,
                "Xx",
                coverage_fraction=0.2,
                seed=0,
                config=self._NO_RELAX_CFG,
                results_dir=tmpdir,
            )

    def test_adatoms_respect_minimum_separation(self, tmp_path):
        # Plan item 10: adatoms must not be packed on top of each other.
        from ase.geometry import get_distances

        from metalsurfer.placement.geometry import _get_covalent_radius
        from metalsurfer.placement.site_coords import _periodic_image_offsets

        slab = Substrate(fcc111("Cu", size=(4, 4, 4), vacuum=8.0), material_type="slab")
        with _scratch(tmp_path) as tmpdir:
            result = deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.5,
                seed=0,
                config=self._NO_RELAX_CFG,
                results_dir=tmpdir,
            )
        n_sub = len(slab.atoms)
        ad_pos = result.atoms.get_positions()[n_sub:]
        assert len(ad_pos) >= 2
        cell = result.atoms.get_cell()
        pbc = result.atoms.get_pbc()
        min_sep = float("inf")
        for off in _periodic_image_offsets(
            np.asarray(cell, dtype=float), np.asarray(pbc, dtype=bool), 10.0
        ):
            dmat = get_distances(ad_pos, ad_pos + off)[1]
            iu = np.triu_indices_from(dmat, k=1)
            if iu[0].size:
                min_sep = min(min_sep, float(np.min(dmat[iu])))
        assert min_sep >= 2.0 * float(_get_covalent_radius("Sn")) - 1e-6

    def test_relaxation_mode_requires_calculator(self):
        slab = self._make_substrate()
        with pytest.raises(ValueError, match="requires a calculator"):
            deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.2,
                relaxation_mode="full",
                config=AdsorptionConfig(),
            )

    def test_relaxation_invoked_for_variants(self, monkeypatch, tmp_path):
        slab = self._make_substrate()

        calls: list[tuple[str, int, int]] = []

        def _fake_relax(
            atoms,
            calculator,
            *,
            mode,
            optimizer_name,
            fmax,
            steps,
            context,
        ):
            _ = optimizer_name
            calls.append((mode, int(steps), len(atoms)))
            return atoms

        class _FakeCalculator:
            def __init__(self):
                self.results = {}

            def get_potential_energy(self, atoms=None, force_consistent=False):
                _ = force_consistent
                return float(len(atoms) if atoms is not None else 0.0)

        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_structure", _fake_relax
        )
        with _scratch(tmp_path) as tmpdir:
            deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.2,
                calculator=_FakeCalculator(),
                results_dir=tmpdir,
                n_variants=3,
                relaxation_mode="full",
                relaxation_steps=12,
                config=AdsorptionConfig(),
            )
        assert len(calls) == 3
        assert all(mode == "full" for mode, _, _ in calls)
        assert all(steps == 12 for _, steps, _ in calls)


# ---------------------------------------------------------------------------
# Combined modifier smoke test
# ---------------------------------------------------------------------------


class TestCombinedModifiers:
    """Verify alloy substitution followed by adatom deposition composes correctly."""

    def test_alloy_then_adatom(self, tmp_path):
        slab = Substrate(
            make_slab(nx=4, ny=4, n_layers=3, symbol="Ru"), material_type="slab"
        )
        n_original = len(slab.atoms)
        with _scratch(tmp_path) as tmpdir:
            alloyed = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.25,
                seed=42,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
            n_cu = alloyed.atoms.get_chemical_symbols().count("Cu")
            assert n_cu > 0
            assert len(alloyed.atoms) == n_original

            decorated = deposit_adatoms(
                alloyed,
                "Sn",
                coverage_fraction=0.2,
                seed=42,
                relaxation_mode="none",
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
            assert len(decorated.atoms) > n_original
            syms = set(decorated.atoms.get_chemical_symbols())
            assert syms == {"Ru", "Cu", "Sn"}


# ---------------------------------------------------------------------------
# _molecule_diameter
# ---------------------------------------------------------------------------


class TestMoleculeDiameter:
    def test_single_atom(self):
        mol = Atoms("C", positions=[[0, 0, 0]])
        assert _molecule_diameter([mol]) == 0.0

    def test_diatomic(self):
        mol = Atoms("O2", positions=[[0, 0, 0], [1.21, 0, 0]])
        assert np.isclose(_molecule_diameter([mol]), 1.21, atol=1e-6)

    def test_takes_max_across_conformers(self):
        small = Atoms("O2", positions=[[0, 0, 0], [1.0, 0, 0]])
        large = Atoms("O2", positions=[[0, 0, 0], [3.0, 0, 0]])
        assert np.isclose(_molecule_diameter([small, large]), 3.0, atol=1e-6)

    def test_empty_conformer_list(self):
        assert _molecule_diameter([]) == 0.0

    def test_water(self):
        water = make_water()
        d = _molecule_diameter([water])
        assert d > 1.0
        assert d < 3.0


# ---------------------------------------------------------------------------
# _perpendicular_heights_2d
# ---------------------------------------------------------------------------


class TestPerpendicularHeights2D:
    def test_orthogonal(self):
        cell = np.array([[10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 20.0]])
        h_a, h_b = _perpendicular_heights_2d(cell)
        assert np.isclose(h_a, 8.0)
        assert np.isclose(h_b, 10.0)

    def test_skewed_60_degree(self):
        cell = np.array([[10.0, 0.0, 0.0], [5.0, 8.66, 0.0], [0.0, 0.0, 20.0]])
        h_a, h_b = _perpendicular_heights_2d(cell)
        area = abs(10.0 * 8.66)
        assert np.isclose(h_a, area / 10.0, atol=1e-12)
        assert np.isclose(h_b, area / np.sqrt(25 + 8.66**2), atol=1e-12)

    def test_degenerate_zero_vector_raises(self):
        cell = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        with pytest.raises(GeometryValidationError, match="degenerate"):
            _perpendicular_heights_2d(cell)


# ---------------------------------------------------------------------------
# compute_minimum_supercell
# ---------------------------------------------------------------------------


class TestComputeMinimumSupercell:
    def test_already_sufficient(self):
        cell = np.array([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=3.0, min_separation=8.0
        )
        assert (nx, ny) == (1, 1)

    def test_needs_symmetric_expansion(self):
        cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=3.0, min_separation=8.0
        )
        assert nx == 3
        assert ny == 3

    def test_asymmetric_expansion(self):
        cell = np.array([[15.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=3.0, min_separation=8.0
        )
        assert nx == 1
        assert ny == 3

    def test_skewed_cell_expansion(self):
        cell = np.array([[4.0, 0.0, 0.0], [2.0, 3.46, 0.0], [0.0, 0.0, 20.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=2.0, min_separation=8.0
        )
        assert nx >= 1
        assert ny >= 1
        h_a, h_b = _perpendicular_heights_2d(cell)
        assert ny * h_a >= 10.0
        assert nx * h_b >= 10.0

    def test_zero_diameter(self):
        cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=0.0, min_separation=8.0
        )
        assert nx == 1
        assert ny == 1

    def test_degenerate_cell_raises(self):
        cell = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        with pytest.raises(GeometryValidationError, match="degenerate"):
            compute_minimum_supercell(cell, molecule_diameter=3.0, min_separation=8.0)


# ---------------------------------------------------------------------------
# validate_substrate
# ---------------------------------------------------------------------------


class TestValidateSubstrate:
    def test_accepts_prepared_slab(self):
        atoms = make_slab()
        validate_substrate(atoms, material_type="slab", config=AdsorptionConfig())

    def test_rejects_misaligned_slab(self):
        atoms = make_slab()
        pos = atoms.get_positions().copy()
        pos[:, 2] += 2.0
        atoms.set_positions(pos, apply_constraint=False)
        with pytest.raises(GeometryValidationError, match="bottom-anchored"):
            validate_substrate(
                atoms,
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_rejects_wrong_pbc(self):
        atoms = make_slab()
        atoms.set_pbc([True, True, True])
        with pytest.raises(GeometryValidationError, match="PBC"):
            validate_substrate(
                atoms,
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_rejects_small_image_separation(self):
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=[True, True, False],
        )
        atoms = apply_surface_constraints(atoms, material_type="slab")
        mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        with pytest.raises(
            GeometryValidationError, match="auto_resize_substrate_for_molecule"
        ):
            validate_substrate(
                atoms,
                material_type="slab",
                config=AdsorptionConfig(),
                conformers=[mol],
            )

    def test_rejects_degenerate_slab_in_plane(self):
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [0, 1.5, 0], [0, 3.0, 0], [0, 4.5, 0]],
            cell=[[0.0, 0.0, 0.0], [0, 3, 0], [0, 0, 20]],
            pbc=[True, True, False],
        )
        atoms = apply_surface_constraints(atoms, material_type="slab")
        with pytest.raises(GeometryValidationError, match="degenerate"):
            validate_substrate(
                atoms,
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_accepts_nanoparticle_with_vacuum_box(self):
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]],
            cell=[20, 20, 20],
            pbc=[False, False, False],
        )
        validate_substrate(
            atoms,
            material_type="nanoparticle",
            config=AdsorptionConfig(),
        )

    def test_accepts_nanoparticle_not_bottom_anchored(self):
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 5], [2, 0, 5], [0, 2, 5], [2, 2, 5]],
            cell=[20, 20, 20],
            pbc=[False, False, False],
        )
        validate_substrate(
            atoms,
            material_type="nanoparticle",
            config=AdsorptionConfig(),
        )

    def test_rejects_nanoparticle_with_tight_box(self):
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]],
            cell=[3, 3, 3],
            pbc=[False, False, False],
        )
        with pytest.raises(GeometryValidationError, match="too tight"):
            validate_substrate(
                atoms,
                material_type="nanoparticle",
                config=AdsorptionConfig(),
            )


class TestAutoResizeSlabForMolecule:
    def test_no_resize_when_already_sufficient(self):
        slab = Substrate(make_slab(), material_type="slab")
        water = make_water()
        result, was_resized = auto_resize_substrate_for_molecule(
            slab, [water], min_separation=8.0
        )
        assert not was_resized
        assert len(result.atoms) == len(slab.atoms)

    def test_resize_expands_slab(self):
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=True,
        )
        slab = Substrate(atoms, material_type="slab")
        mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        result, was_resized = auto_resize_substrate_for_molecule(
            slab, [mol], min_separation=8.0
        )
        assert was_resized
        assert len(result.atoms) > len(slab.atoms)
        new_cell = np.array(result.atoms.get_cell())
        h_a, h_b = _perpendicular_heights_2d(new_cell)
        assert min(h_a, h_b) >= 5.0 + 8.0

    def test_does_not_modify_original(self):
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=True,
        )
        slab = Substrate(atoms, material_type="slab")
        original_len = len(slab.atoms)
        mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        _, was_resized = auto_resize_substrate_for_molecule(
            slab, [mol], min_separation=8.0
        )
        assert was_resized
        assert len(slab.atoms) == original_len

    def test_preserves_pbc(self):
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=[True, True, True],
        )
        slab = Substrate(atoms, material_type="slab")
        mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        result, _ = auto_resize_substrate_for_molecule(slab, [mol], min_separation=8.0)
        assert list(result.atoms.get_pbc()) == [True, True, True]


# ---------------------------------------------------------------------------
# _write_clean_xyz
# ---------------------------------------------------------------------------


class TestWriteCleanXyz:
    def test_roundtrip(self, tmp_path):
        atoms = make_slab(nx=2, ny=2, n_layers=1)
        with _scratch(tmp_path) as tmpdir:
            path = os.path.join(tmpdir, "test.xyz")
            _write_clean_xyz(atoms, path)
            assert os.path.exists(path)
            with open(path) as f:
                lines = f.readlines()
            assert int(lines[0].strip()) == len(atoms)


def test_deposit_adatoms_height_follows_tilted_slab_normal(tmp_path):
    """Adatom offset must follow site/slab normal, not Cartesian +z."""
    from metalsurfer.placement.site_coords import _slab_normal

    # Orthorhombic slab then tilt c so normal is not [0,0,1]
    a = 2.7
    positions = []
    for iz in range(3):
        for ix in range(3):
            for iy in range(3):
                positions.append([ix * a, iy * a, iz * a])
    atoms = Atoms("Cu" * len(positions), positions=positions)
    atoms.set_cell([3 * a, 3 * a, 3 * a + 12.0])
    atoms.set_pbc([True, True, False])
    # Shear cell so slab normal tilts in xz
    cell = atoms.get_cell().array.copy()
    cell[2, 0] = 4.0
    atoms.set_cell(cell, scale_atoms=False)

    height = 1.8
    config = AdsorptionConfig(seed=0, slab_relaxation_mode="none")
    result = deposit_adatoms(
        atoms,
        "H",
        coverage_fraction=0.15,
        n_variants=1,
        adsorption_height=height,
        material_type="slab",
        config=config,
        results_dir=str(tmp_path),
    )
    n_base = len(atoms)
    ad_pos = result.atoms.get_positions()[n_base:]
    assert len(ad_pos) >= 1
    n_hat = _slab_normal(np.asarray(result.atoms.get_cell(), dtype=float))
    base_pos = result.atoms.get_positions()[:n_base]
    base_h = base_pos @ n_hat
    top_h = float(np.max(base_h))
    hollow_sites = get_hollow_sites_for_adatoms(
        atoms,
        top_layer_tolerance=config.top_layer_tolerance,
        material_type="slab",
        site_equivalence_tolerance=config.site_equivalence_tolerance,
    )
    expected_targets = []
    for site in hollow_sites:
        normal = np.asarray(site.normal, dtype=float)
        nrm = float(np.linalg.norm(normal))
        if nrm > 1e-12:
            normal = normal / nrm
        expected_targets.append(site.xyz + float(height) * normal)
    for p in ad_pos:
        h = float(np.dot(p, n_hat))
        assert h > top_h + 0.3, f"adatom height along normal {h:.3f} vs top {top_h:.3f}"
        # Cartesian z alone would be z_max + height; with tilted normal that
        # Cartesian target differs from the normal-aware height.
        z_max = float(np.max(base_pos[:, 2]))
        cartesian_target_z = z_max + height
        assert (
            abs(p[2] - cartesian_target_z) > 0.05
            or abs(float(np.dot(n_hat, [0, 0, 1])) - 1.0) < 1e-6
        )
        # Each adatom sits adsorption_height along the site normal from a hollow.
        dists = [float(np.linalg.norm(p - target)) for target in expected_targets]
        assert min(dists) < 0.05, (
            f"adatom at {p} not on any hollow+height target (min dist {min(dists):.3f})"
        )
