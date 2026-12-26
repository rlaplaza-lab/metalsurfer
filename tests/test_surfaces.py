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

from metalsurfer._geom_pbc import reciprocal_plane_spacings
from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import GeometryValidationError, OptimizationError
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
    _relax_slab_structure,
)

from .conftest import StubCalculator, make_slab, make_water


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
            match=rf"{self._FRACTION_KWARG} must be in \[0\.0, 1\.0\]",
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


def _install_fake_fairchem_oc(
    monkeypatch,
    *,
    slab_factory,
    bulk_src_id_override: str | None = None,
) -> None:
    """Install a minimal fake ``fairchem.data.oc.core`` module in ``sys.modules``."""
    core: object = types.ModuleType("fairchem.data.oc.core")

    class _FakeBulk:
        def __init__(self, bulk_src_id_from_db):
            self.bulk_src_id_from_db = bulk_src_id_from_db
            self.src_id = (
                bulk_src_id_override
                if bulk_src_id_override is not None
                else bulk_src_id_from_db
            )

    class _FakeSlab:
        @staticmethod
        def from_bulk_get_specific_millers(bulk, specific_millers):
            return slab_factory(bulk, specific_millers)

    core.Bulk = _FakeBulk  # type: ignore[attr-defined]
    core.Slab = _FakeSlab  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fairchem", types.ModuleType("fairchem"))
    monkeypatch.setitem(sys.modules, "fairchem.data", types.ModuleType("fairchem.data"))
    monkeypatch.setitem(
        sys.modules, "fairchem.data.oc", types.ModuleType("fairchem.data.oc")
    )
    monkeypatch.setitem(sys.modules, "fairchem.data.oc.core", core)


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
        _install_fake_fairchem_oc(
            monkeypatch,
            slab_factory=lambda _b, _m: [
                types.SimpleNamespace(atoms=fcc111("Al", size=(2, 2, 2), vacuum=8.0))
            ],
        )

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
        _install_fake_fairchem_oc(monkeypatch, slab_factory=lambda _b, _m: [])

        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(GeometryValidationError, match="No slabs were generated"),
        ):
            create_slab_from_bulk(
                bulk_id="mp-23",
                miller_indices=(1, 1, 1),
                supercell=(1, 1, 1),
                results_dir=tmpdir,
                relaxation_mode="none",
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_create_slab_from_bulk_missing_src_id_raises(self, monkeypatch, tmp_path):
        """A bulk id absent from the FairChem database must fail loudly.

        FairChem falls back to a RANDOM bulk with only a warning when the src
        id is unknown; metalsurfer must not build a slab from the wrong
        material.
        """
        _install_fake_fairchem_oc(
            monkeypatch,
            bulk_src_id_override="mp-999-random-fallback",
            slab_factory=lambda _b, _m: pytest.fail(
                "must not be called after a src-id mismatch"
            ),
        )

        with pytest.raises(GeometryValidationError, match="not found in the FairChem"):
            create_slab_from_bulk(
                bulk_id="mp-2657",
                miller_indices=(1, 1, 0),
                supercell=(1, 1, 1),
                results_dir=str(tmp_path),
                relaxation_mode="none",
                material_type="slab",
                config=AdsorptionConfig(),
            )

    def test_create_slab_from_bulk_relaxation_requires_calculator(
        self, monkeypatch, tmp_path
    ):
        _install_fake_fairchem_oc(
            monkeypatch,
            slab_factory=lambda _b, _m: pytest.fail(
                "must fail missing calculator before slab cleavage"
            ),
        )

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

    @pytest.mark.parametrize(
        ("host", "guest", "fraction"),
        [("Ru", "Cu", 0.0), ("Ru", "Cu", 1.0), ("Ru", "Cu", 0.25), ("Cu", "Sn", 0.0)],
    )
    def test_replacement_counts(self, tmp_path, host, guest, fraction):
        slab = Substrate(make_slab(symbol=host), material_type="slab")
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                host,
                guest,
                guest_fraction=fraction,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        syms = result.atoms.get_chemical_symbols()
        assert syms.count(guest) == int(round(len(slab.atoms) * fraction))

    def test_no_host_atoms_raises(self, tmp_path):
        slab = Substrate(make_slab(symbol="Cu"), material_type="slab")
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

    def test_propagates_optimization_error_without_rewrapping(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()
        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_structure",
            lambda *_a, **_k: (_ for _ in ()).throw(
                OptimizationError("inner relax boom")
            ),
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
                calculator=StubCalculator(energy=0.0),
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )

    def test_wraps_non_optimization_runtime_error(self, monkeypatch, tmp_path):
        slab = self._make_substrate()
        calc = StubCalculator(fail_exc=RuntimeError("energy readout failed"))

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

    def test_ranking_preserves_batch_failure_cause_and_forwards_config(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()
        batch_err = RuntimeError("batch OOM")
        calc = StubCalculator(fail_exc=RuntimeError("variant energy failed"))
        calc._model = object()
        seen_configs: list[object] = []

        def _failing_batch(*_args, **kwargs):
            seen_configs.append(kwargs.get("config"))
            raise batch_err

        monkeypatch.setattr("metalsurfer.optimization.batch_static", _failing_batch)
        cfg = AdsorptionConfig(autobatcher_max_memory_padding=0.25)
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
                calculator=calc,
                n_variants=2,
                results_dir=tmpdir,
                config=cfg,
            )
        assert exc_info.value.__cause__ is batch_err
        assert seen_configs == [cfg]

    def test_ranking_falls_through_when_batch_energies_invalid(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()
        calc = StubCalculator(energy=-3.5)
        calc._model = object()
        monkeypatch.setattr(
            "metalsurfer.optimization.batch_static",
            lambda variants, *_a, **_k: [(float("nan"), None) for _ in variants],
        )
        with _scratch(tmp_path) as tmpdir:
            result = substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relax=False,
                calculator=calc,
                n_variants=2,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        assert calc.calls == 2
        assert result.atoms.get_chemical_symbols().count("Cu") == round(
            len(slab.atoms) * 0.5
        )


# ---------------------------------------------------------------------------
# _relax_slab_structure constraint restoration
# ---------------------------------------------------------------------------


def test_relax_slab_structure_restores_caller_constraints():
    from ase.constraints import FixAtoms

    slab = Substrate(make_slab(nx=3, ny=3, n_layers=2), material_type="slab")
    frozen = list(range(len(slab.atoms)))
    slab.atoms.set_constraint(FixAtoms(indices=frozen))
    assert list(slab.atoms.get_pbc()) == [True, True, False]

    relaxed = _relax_slab_structure(
        slab.atoms,
        StubCalculator(energy=0.0),
        mode="ionic_only",
        optimizer_name="fire",
        fmax=0.1,
        steps=1,
    )
    restored = [c for c in relaxed.constraints if isinstance(c, FixAtoms)]
    assert restored, "caller FixAtoms constraints were not restored"
    assert list(restored[0].index) == frozen
    assert list(relaxed.get_pbc()) == [True, True, False]


def test_relax_slab_structure_propagates_dependency_missing():
    """DependencyMissingError from the optimizer must not become OptimizationError."""
    from metalsurfer.exceptions import DependencyMissingError

    def _missing_forces(_atoms):
        raise DependencyMissingError("torch-sim", "TorchSimCalculator.calculate")

    slab = make_slab(nx=2, ny=2, n_layers=1)
    with pytest.raises(DependencyMissingError, match="TorchSimCalculator"):
        _relax_slab_structure(
            slab,
            StubCalculator(energy=0.0, forces_fn=_missing_forces),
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
            config=None,
            context,
        ):
            _ = optimizer_name, config
            calls.append((mode, int(steps), len(atoms)))
            return atoms

        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_structure", _fake_relax
        )
        with _scratch(tmp_path) as tmpdir:
            deposit_adatoms(
                slab,
                "Sn",
                coverage_fraction=0.2,
                calculator=StubCalculator(
                    energy_fn=lambda a: float(len(a) if a is not None else 0.0)
                ),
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
        assert _molecule_diameter([make_water()]) == pytest.approx(
            np.hypot(1.20, 0.93), abs=1e-6
        )


class TestComputeMinimumSupercell:
    @pytest.mark.parametrize(
        ("cell", "diameter", "expected"),
        [
            ([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0]], 3.0, (1, 1)),
            ([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]], 3.0, (3, 3)),
            ([[15.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]], 3.0, (1, 3)),
            ([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]], 0.0, (1, 1)),
        ],
    )
    def test_orthogonal_cells(self, cell, diameter, expected):
        assert (
            compute_minimum_supercell(
                np.array(cell), molecule_diameter=diameter, min_separation=8.0
            )
            == expected
        )

    def test_skewed_cell_expansion(self):
        cell = np.array([[4.0, 0.0, 0.0], [2.0, 3.46, 0.0], [0.0, 0.0, 20.0]])
        nx, ny = compute_minimum_supercell(
            cell, molecule_diameter=2.0, min_separation=8.0
        )
        spacings = reciprocal_plane_spacings(cell[:2])
        assert nx >= 1 and ny >= 1
        assert nx * spacings[0] >= 10.0
        assert ny * spacings[1] >= 10.0

    def test_degenerate_cell_raises(self):
        cell = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        with pytest.raises(GeometryValidationError, match="degenerate"):
            compute_minimum_supercell(cell, molecule_diameter=3.0, min_separation=8.0)


# ---------------------------------------------------------------------------
# validate_substrate
# ---------------------------------------------------------------------------


class TestValidateSubstrate:
    def test_accepts_prepared_slab(self):
        validate_substrate(make_slab(), material_type="slab", config=AdsorptionConfig())

    @pytest.mark.parametrize(
        ("z_offset", "cell_len", "error_match"),
        [
            (0.0, 20.0, None),
            (5.0, 20.0, None),
            (0.0, 3.0, "too tight"),
        ],
    )
    def test_nanoparticle_box_validation(self, z_offset, cell_len, error_match):
        atoms = Atoms(
            "Pt4",
            positions=[
                [0, 0, z_offset],
                [2, 0, z_offset],
                [0, 2, z_offset],
                [2, 2, z_offset],
            ],
            cell=[cell_len, cell_len, cell_len],
            pbc=[False, False, False],
        )
        if error_match is None:
            validate_substrate(
                atoms, material_type="nanoparticle", config=AdsorptionConfig()
            )
        else:
            with pytest.raises(GeometryValidationError, match=error_match):
                validate_substrate(
                    atoms, material_type="nanoparticle", config=AdsorptionConfig()
                )

    def test_rejects_misaligned_and_wrong_pbc_slab(self):
        atoms = make_slab()
        pos = atoms.get_positions().copy()
        pos[:, 2] += 2.0
        atoms.set_positions(pos, apply_constraint=False)
        with pytest.raises(GeometryValidationError, match="bottom-anchored"):
            validate_substrate(atoms, material_type="slab", config=AdsorptionConfig())

        bad_pbc = make_slab()
        bad_pbc.set_pbc([True, True, True])
        with pytest.raises(GeometryValidationError, match="PBC"):
            validate_substrate(bad_pbc, material_type="slab", config=AdsorptionConfig())

    def test_rejects_small_image_separation_and_degenerate_slab(self):
        atoms = apply_surface_constraints(
            Atoms(
                "Ru4",
                positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
                cell=[3, 3, 20],
                pbc=[True, True, False],
            ),
            material_type="slab",
        )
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

        degen = apply_surface_constraints(
            Atoms(
                "Ru4",
                positions=[[0, 0, 0], [0, 1.5, 0], [0, 3.0, 0], [0, 4.5, 0]],
                cell=[[0.0, 0.0, 0.0], [0, 3, 0], [0, 0, 20]],
                pbc=[True, True, False],
            ),
            material_type="slab",
        )
        with pytest.raises(GeometryValidationError, match="degenerate"):
            validate_substrate(degen, material_type="slab", config=AdsorptionConfig())


class TestAutoResizeSlabForMolecule:
    @staticmethod
    def _small_ru_slab_and_mol(*, pbc=True) -> tuple[Substrate, list[Atoms]]:
        atoms = Atoms(
            "Ru4",
            positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0]],
            cell=[3, 3, 20],
            pbc=pbc,
        )
        mol = Atoms("C2", positions=[[0, 0, 0], [5, 0, 0]])
        return Substrate(atoms, material_type="slab"), [mol]

    def test_no_resize_when_already_sufficient(self):
        slab = Substrate(make_slab(), material_type="slab")
        water = make_water()
        result, was_resized = auto_resize_substrate_for_molecule(
            slab, [water], min_separation=8.0
        )
        assert not was_resized
        assert len(result.atoms) == len(slab.atoms)

    def test_resize_expands_slab(self):
        slab, mols = self._small_ru_slab_and_mol()
        result, was_resized = auto_resize_substrate_for_molecule(
            slab, mols, min_separation=8.0
        )
        assert was_resized
        assert len(result.atoms) > len(slab.atoms)
        new_cell = np.array(result.atoms.get_cell())
        assert float(np.min(reciprocal_plane_spacings(new_cell[:2]))) >= 5.0 + 8.0

    def test_does_not_modify_original(self):
        slab, mols = self._small_ru_slab_and_mol()
        original_len = len(slab.atoms)
        _, was_resized = auto_resize_substrate_for_molecule(
            slab, mols, min_separation=8.0
        )
        assert was_resized
        assert len(slab.atoms) == original_len

    def test_preserves_pbc(self):
        slab, mols = self._small_ru_slab_and_mol(pbc=[True, True, True])
        result, _ = auto_resize_substrate_for_molecule(slab, mols, min_separation=8.0)
        assert list(result.atoms.get_pbc()) == [True, True, True]


def test_deposit_adatoms_height_follows_tilted_slab_normal(tmp_path):
    """Adatom offset must follow tilted slab normal, not Cartesian +z."""
    from metalsurfer.placement.site_coords import _slab_normal

    a = 2.7
    positions = [
        [ix * a, iy * a, iz * a]
        for iz in range(3)
        for ix in range(3)
        for iy in range(3)
    ]
    atoms = Atoms("Cu" * len(positions), positions=positions)
    atoms.set_cell([3 * a, 3 * a, 3 * a + 12.0])
    atoms.set_pbc([True, True, False])
    # Rotate both cell and atomic positions around y by 25° so a×b tilts away from +z.
    theta = np.deg2rad(25.0)
    rot = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=float,
    )
    atoms.set_cell(np.asarray(atoms.get_cell(), dtype=float) @ rot.T, scale_atoms=False)
    atoms.set_positions(atoms.get_positions() @ rot.T)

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
    assert abs(float(np.dot(n_hat, [0.0, 0.0, 1.0]))) < 0.95
    base_pos = result.atoms.get_positions()[:n_base]
    base_h = base_pos @ n_hat
    top_h = float(np.max(base_h))
    hollow_sites = get_hollow_sites_for_adatoms(
        atoms,
        top_layer_tolerance=config.top_layer_tolerance,
        material_type="slab",
        site_equivalence_tolerance=config.site_equivalence_tolerance,
    )
    expected_targets = [
        site.xyz + float(height) * np.asarray(site.normal, dtype=float)
        for site in hollow_sites
    ]
    z_max = float(np.max(base_pos[:, 2]))
    cartesian_target_z = z_max + height
    for p in ad_pos:
        h = float(np.dot(p, n_hat))
        assert h > top_h + 0.3, f"adatom height along normal {h:.3f} vs top {top_h:.3f}"
        assert abs(p[2] - cartesian_target_z) > 0.05
        dists = [float(np.linalg.norm(p - target)) for target in expected_targets]
        assert min(dists) < 0.05, (
            f"adatom at {p} not on any hollow+height target (min dist {min(dists):.3f})"
        )


def test_relax_slab_structure_restores_multiple_constraints_and_masks_2d_cell():
    """Multiple caller constraints must not splat-crash, and 2D slabs mask c-strain."""
    from ase.constraints import FixAtoms, FixBondLengths

    from .conftest import make_nanoparticle

    # Strong compressive zz/xz/yz stress that would collapse c if unmasked!
    stress_calc = StubCalculator(
        energy=-10.0, stress=np.array([0.0, 0.0, 5.0, 2.0, 2.0, 0.0], dtype=float)
    )
    slab = make_slab(nx=3, ny=3, n_layers=2)
    slab.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths(pairs=[[2, 3]])])
    c_before = slab.get_cell().array[2].copy()

    relaxed = _relax_slab_structure(
        slab,
        stress_calc,
        mode="full",
        optimizer_name="fire",
        fmax=0.05,
        steps=3,
    )
    assert len(relaxed.constraints) == 2
    assert isinstance(relaxed.constraints[0], FixAtoms)
    assert isinstance(relaxed.constraints[1], FixBondLengths)
    assert list(relaxed.get_pbc()) == [True, True, False]
    np.testing.assert_allclose(relaxed.get_cell().array[2], c_before, atol=1e-12)

    # 0D nanoparticles must reject cell_only and full relaxation modes.
    np_atoms = make_nanoparticle()
    for bad_mode in ("cell_only", "full"):
        with pytest.raises(ValueError, match="non-periodic"):
            _relax_slab_structure(
                np_atoms,
                stress_calc,
                mode=bad_mode,
                optimizer_name="lbfgs",
                fmax=0.1,
                steps=1,
            )


def test_mixed_pbc_alloy_and_adatom_scoring_preserves_material_pbc(tmp_path):
    """UMA-like calculators rejecting mixed PBC still score variants and return [T,T,F]."""

    def _check_uniform_pbc(atoms):
        assert atoms is not None
        pbc = [bool(x) for x in atoms.get_pbc()]
        if pbc not in ([True, True, True], [False, False, False]):
            raise ValueError(f"mixed PBC {pbc} rejected by UMA")

    calc = StubCalculator(
        energy_fn=lambda atoms: (_check_uniform_pbc(atoms), -float(len(atoms)))[1],
        forces_fn=lambda atoms: (
            _check_uniform_pbc(atoms),
            np.zeros_like(atoms.get_positions()),
        )[1],
    )
    base = Substrate(
        make_slab(nx=3, ny=3, n_layers=2, symbol="Ru"), material_type="slab"
    )
    assert list(base.atoms.get_pbc()) == [True, True, False]

    alloyed = substitute_alloy(
        base,
        "Ru",
        "Cu",
        guest_fraction=0.25,
        calculator=calc,
        n_variants=2,
        relax=True,
        config=AdsorptionConfig(slab_relaxation_steps=1),
        results_dir=str(tmp_path),
    )
    assert list(alloyed.atoms.get_pbc()) == [True, True, False]

    decorated = deposit_adatoms(
        alloyed,
        "Sn",
        coverage_fraction=0.2,
        calculator=calc,
        n_variants=2,
        relaxation_mode="ionic_only",
        relaxation_steps=1,
        config=AdsorptionConfig(write_vasp_inputs=True),
        results_dir=str(tmp_path),
    )
    assert list(decorated.atoms.get_pbc()) == [True, True, False]
    # Written POSCAR must contain Selective dynamics with all atoms frozen ("F F F").
    poscar_files = list(tmp_path.glob("clean_slab_Sn*_POSCAR"))
    assert len(poscar_files) == 1
    poscar_text = poscar_files[0].read_text()
    assert "Selective dynamics" in poscar_text
    assert "T T T" not in poscar_text


def test_material_aware_sizing_nanoparticle_not_repeated_and_porous_3d():
    """Nanoparticles never repeat; porous cells repeat in 3D across all axes."""
    from metalsurfer.surface_prep import validate_substrate_conformer_sizing

    from .conftest import make_nanoparticle

    np_sub = Substrate(make_nanoparticle(), material_type="nanoparticle")
    big_mol = Atoms("C2", positions=[[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]])
    resized_np, was_resized_np = auto_resize_substrate_for_molecule(
        np_sub, [big_mol], min_separation=8.0
    )
    assert was_resized_np is False
    assert len(resized_np.atoms) == len(np_sub.atoms)
    validate_substrate_conformer_sizing(
        np_sub, conformers=[big_mol], config=AdsorptionConfig()
    )

    porous_atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]],
        cell=[6.0, 20.0, 6.0],
        pbc=[True, True, True],
    )
    porous_sub = Substrate(porous_atoms, material_type="porous")
    mol = Atoms("C2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    with pytest.raises(GeometryValidationError, match=r"\(2, 1, 2\)"):
        validate_substrate_conformer_sizing(
            porous_sub,
            conformers=[mol],
            config=AdsorptionConfig(min_pbc_image_separation=8.0),
        )
    resized_porous, was_resized_porous = auto_resize_substrate_for_molecule(
        porous_sub, [mol], min_separation=8.0
    )
    assert was_resized_porous is True
    assert len(resized_porous.atoms) == 2 * 1 * 2 * len(porous_atoms)
    np.testing.assert_allclose(
        resized_porous.atoms.get_cell().lengths(), [12.0, 20.0, 12.0]
    )


def test_create_slab_from_bulk_coerces_millers_and_checks_slab_supercell(
    monkeypatch, caplog, tmp_path
):
    seen_millers: list[object] = []

    def _make_slabs(_bulk, specific_millers):
        assert isinstance(specific_millers, tuple)
        seen_millers.append(specific_millers)
        s1 = types.SimpleNamespace(atoms=fcc111("Al", size=(2, 2, 2), vacuum=5.0))
        s2 = types.SimpleNamespace(atoms=fcc111("Al", size=(2, 2, 2), vacuum=5.0))
        return [s1, s2]

    _install_fake_fairchem_oc(monkeypatch, slab_factory=_make_slabs)

    with pytest.raises(GeometryValidationError, match=r"supercell\[2\] must be 1"):
        create_slab_from_bulk(
            "mp-134",
            miller_indices=[1, 1, 1],
            supercell=(2, 2, 2),
            results_dir=str(tmp_path),
            material_type="slab",
            relaxation_mode="none",
            config=AdsorptionConfig(),
        )

    with caplog.at_level(logging.INFO, logger="metalsurfer.surface_prep._surfaces"):
        sub = create_slab_from_bulk(
            "mp-134",
            miller_indices=[1, 1, 1],
            supercell=(1, 1, 1),
            results_dir=str(tmp_path),
            material_type="slab",
            relaxation_mode="none",
            config=AdsorptionConfig(),
        )
    assert seen_millers == [(1, 1, 1)]
    assert list(sub.atoms.get_pbc()) == [True, True, False]
    assert any("2 slab terminations" in r.getMessage() for r in caplog.records)


def test_tilted_c_vacuum_and_alignment():
    """Tilted c-vector with ||c|| >= 18 A but c_perp < 18 A must fail until aligned."""
    atoms = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    cell = atoms.get_cell().array.copy()
    # ||c|| = sqrt(20^2 + 10^2) = 22.36 A, but c_perp = 10.0 A < 18.0 A!
    cell[2] = np.array([20.0, 0.0, 10.0])
    atoms.set_cell(cell, scale_atoms=False)

    with pytest.raises(GeometryValidationError, match="perpendicular c-spacing"):
        validate_substrate(atoms, material_type="slab", config=AdsorptionConfig())

    aligned = ensure_slab_z_alignment(atoms)
    assert aligned.get_cell().array[2, 2] >= 18.0 - 1e-9
    validate_substrate(aligned, material_type="slab", config=AdsorptionConfig())


def test_accept_substrate_for_api_rejects_bare_atoms_and_accepts_substrate() -> None:
    from metalsurfer.surface_prep import accept_substrate_for_api

    cfg = AdsorptionConfig()
    with pytest.raises(TypeError, match="Substrate"):
        accept_substrate_for_api(make_slab(), config=cfg)

    sub = Substrate(make_slab(), material_type="slab", finalized=True)
    assert accept_substrate_for_api(sub, config=cfg) is sub


def test_surface_prep_torchsim_relaxation_and_batched_deposit_adatoms(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """TorchSim-backed calculator routes ionic_only & deposit_adatoms through one batch."""
    from ase.constraints import FixAtoms, FixBondLengths

    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.surface_prep._surfaces import (
        _can_relax_with_torchsim,
        _relax_slab_structure,
        deposit_adatoms,
    )

    slab = make_slab(nx=3, ny=3, n_layers=2)
    slab.set_pbc([True, True, False])
    slab.set_constraint(FixAtoms(indices=[0, 1, 2]))

    ts_calc = TorchSimCalculator(
        object(), model_name="uma-s-1p1", device="cpu", task_name="oc20"
    )
    # 2D slab ionic_only is eligible; 2D slab cell_only/full falls back to ASE UnitCellFilter(mask=...).
    assert _can_relax_with_torchsim([slab], ts_calc, mode="ionic_only") is True
    assert _can_relax_with_torchsim([slab], ts_calc, mode="full") is False

    # 3D porous structure IS eligible for cell_only / full via TorchSim CellFilter.unit.
    porous = slab.copy()
    porous.set_pbc([True, True, True])
    assert _can_relax_with_torchsim([porous], ts_calc, mode="full") is True

    # Non-FixAtoms constraints fall back to ASE.
    bond_constrained = slab.copy()
    bond_constrained.set_constraint(FixBondLengths([[0, 1]]))
    assert (
        _can_relax_with_torchsim([bond_constrained], ts_calc, mode="ionic_only")
        is False
    )

    batch_calls: list[int] = []

    def _fake_relax_batched(structures, _ts_model, **_kwargs):
        items = list(structures)
        batch_calls.append(len(items))
        return [
            (at.copy(), -10.0 - 0.5 * idx, np.zeros((len(at), 3)))
            for idx, at in enumerate(items)
        ]

    monkeypatch.setattr(
        "metalsurfer.optimization._optimize.relax_structures_batched",
        _fake_relax_batched,
    )
    monkeypatch.setattr(
        "metalsurfer.optimization.batch_static",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("precomputed TorchSim energy should skip batch_static")
        ),
    )

    relaxed_single = _relax_slab_structure(
        slab,
        ts_calc,
        mode="ionic_only",
        optimizer_name="lbfgs",
        fmax=0.05,
        steps=10,
    )
    assert batch_calls == [1]
    assert list(relaxed_single.get_pbc()) == [True, True, False]
    assert len(relaxed_single.constraints) == 1
    assert relaxed_single.get_potential_energy() == pytest.approx(-10.0)

    # deposit_adatoms with n_variants=4 batches all 4 variants into ONE call
    # and ranks directly from precomputed TorchSimCalculator energies!
    batch_calls.clear()
    deposited = deposit_adatoms(
        Substrate(slab, material_type="slab"),
        "Cu",
        coverage_fraction=0.25,
        calculator=ts_calc,
        n_variants=4,
        results_dir=str(tmp_path / "adatoms_ts"),
        config=AdsorptionConfig(device="cpu", slab_relaxation_mode="ionic_only"),
    )
    assert batch_calls == [4]
    assert list(deposited.atoms.get_pbc()) == [True, True, False]
    assert "Cu" in deposited.atoms.get_chemical_symbols()


def test_reference_slab_artifacts_skips_zero_cell_poscar_and_sheared_margins(tmp_path):
    """Zero-cell NP skips POSCAR write cleanly; _vacuum_margins_ang uses plane spacings."""
    from metalsurfer.surface_prep._surfaces import (
        _save_reference_slab_artifacts,
        _vacuum_margins_ang,
    )

    zero_np = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    _save_reference_slab_artifacts(
        zero_np, results_dir=str(tmp_path), stem="np_zero", write_vasp=True
    )
    assert (tmp_path / "np_zero.xyz").is_file()
    assert not (tmp_path / "np_zero_POSCAR").exists()

    # Sheared box: vector length b = sqrt(10^2 + 10^2) ~ 14.14, but plane spacing = 10.0.
    sheared = Atoms(
        "Pt2",
        positions=[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]],
        cell=[[10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=False,
    )
    margins = _vacuum_margins_ang(sheared)
    # Plane spacing along a is 10 / sqrt(2) ~ 7.071; fractional span along a is 0.1 -> ~6.364.
    assert margins[0] < 7.5
    assert margins[1] == pytest.approx(10.0, abs=1e-6)


def test_relaxation_settings_and_structure_validate_inputs():
    from metalsurfer.surface_prep._surfaces import _resolve_slab_relaxation_settings

    cfg = AdsorptionConfig(device="cpu")
    with pytest.raises(ValueError, match="relaxation_mode"):
        _resolve_slab_relaxation_settings(cfg, relaxation_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="relaxation_optimizer"):
        _resolve_slab_relaxation_settings(cfg, relaxation_optimizer="sgd")  # type: ignore[arg-type]
    for bad_fmax in (0.0, -0.05, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="relaxation_fmax"):
            _resolve_slab_relaxation_settings(cfg, relaxation_fmax=bad_fmax)  # type: ignore[arg-type]
    for bad_steps in (0, -5, True, 1.5):
        with pytest.raises(ValueError, match="relaxation_steps"):
            _resolve_slab_relaxation_settings(cfg, relaxation_steps=bad_steps)  # type: ignore[arg-type]

    slab = make_slab(nx=2, ny=2, n_layers=1)
    with pytest.raises(ValueError, match="mode"):
        _relax_slab_structure(
            slab,
            object(),
            mode="bogus",
            optimizer_name="lbfgs",
            fmax=0.05,
            steps=5,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="optimizer"):
        _relax_slab_structure(
            slab,
            object(),
            mode="ionic_only",
            optimizer_name="sgd",
            fmax=0.05,
            steps=5,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="fmax"):
        _relax_slab_structure(
            slab, object(), mode="ionic_only", optimizer_name="lbfgs", fmax=0.0, steps=5
        )
    with pytest.raises(ValueError, match="steps"):
        _relax_slab_structure(
            slab,
            object(),
            mode="ionic_only",
            optimizer_name="lbfgs",
            fmax=0.05,
            steps=0,
        )


def test_ensure_slab_z_alignment_empty_atoms_and_vacuum_error_wording():
    with pytest.raises(GeometryValidationError, match="Substrate has no atoms"):
        ensure_slab_z_alignment(Atoms())

    tight = make_slab(nx=2, ny=2, n_layers=2, spacing=2.0)
    cell = tight.get_cell().array.copy()
    cell[2, 2] = 6.0  # only 4 A total vacuum (< 7.5 A threshold)
    tight.set_cell(cell, scale_atoms=False)
    with pytest.raises(
        GeometryValidationError, match="Insufficient vacuum above the top surface layer"
    ):
        validate_substrate(
            tight,
            material_type="slab",
            config=AdsorptionConfig(),
            require_bottom_anchor=True,
        )
    with pytest.raises(GeometryValidationError, match="Insufficient total slab vacuum"):
        validate_substrate(
            tight,
            material_type="slab",
            config=AdsorptionConfig(),
            require_bottom_anchor=False,
        )


def test_create_slab_from_bulk_clears_fairchem_partial_constraints(
    monkeypatch, tmp_path
):
    from ase.constraints import FixAtoms

    def _make_constrained(_bulk, _millers):
        atoms = fcc111("Al", size=(2, 2, 3), vacuum=8.0)
        atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
        return [types.SimpleNamespace(atoms=atoms)]

    _install_fake_fairchem_oc(monkeypatch, slab_factory=_make_constrained)

    sub = create_slab_from_bulk(
        bulk_id="mp-134",
        miller_indices=(1, 1, 1),
        supercell=(1, 1, 1),
        results_dir=str(tmp_path),
        relaxation_mode="none",
        material_type="slab",
        config=AdsorptionConfig(),
    )
    assert not sub.atoms.constraints


def test_deposit_adatoms_ase_fallback_skips_failing_variant_and_raises_if_all_fail(
    monkeypatch, caplog, tmp_path
):
    slab = Substrate(make_slab(nx=4, ny=4, n_layers=3), material_type="slab")
    attempt = {"n": 0}

    def _flaky_relax(atoms, *_args, **_kwargs):
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise OptimizationError("variant 0 diverged")
        return atoms

    monkeypatch.setattr(
        "metalsurfer.surface_prep._surfaces._relax_slab_structure", _flaky_relax
    )
    with (
        _scratch(tmp_path) as tmpdir,
        caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"),
    ):
        res = deposit_adatoms(
            slab,
            "Sn",
            coverage_fraction=0.2,
            calculator=StubCalculator(energy=-5.0),
            n_variants=3,
            relaxation_mode="ionic_only",
            results_dir=tmpdir,
            config=AdsorptionConfig(),
        )
    assert len(res.atoms) > len(slab.atoms)
    assert any(
        "variant 0 relaxation failed; skipping" in r.getMessage()
        for r in caplog.records
    )

    monkeypatch.setattr(
        "metalsurfer.surface_prep._surfaces._relax_slab_structure",
        lambda *_a, **_k: (_ for _ in ()).throw(OptimizationError("boom")),
    )
    with (
        _scratch(tmp_path) as tmpdir,
        pytest.raises(OptimizationError, match="failed for all"),
    ):
        deposit_adatoms(
            slab,
            "Sn",
            coverage_fraction=0.2,
            calculator=StubCalculator(energy=-5.0),
            n_variants=2,
            relaxation_mode="ionic_only",
            results_dir=tmpdir,
            config=AdsorptionConfig(),
        )


def test_alloy_and_adatoms_skip_duplicate_subsets_when_exhausted(monkeypatch, tmp_path):
    slab = Substrate(
        make_slab(nx=3, ny=3, n_layers=2, symbol="Ru"), material_type="slab"
    )
    scored_alloy: list[int] = []

    # guest_fraction=1.0 has only 1 unique subset; n_variants=5 must score it once.
    with _scratch(tmp_path) as tmpdir:
        substitute_alloy(
            slab,
            "Ru",
            "Cu",
            guest_fraction=1.0,
            calculator=StubCalculator(
                energy_fn=lambda a: (scored_alloy.append(len(a)), -1.0)[1]
            ),
            n_variants=5,
            relax=False,
            results_dir=tmpdir,
            config=AdsorptionConfig(),
        )
    assert len(scored_alloy) == 1

    # coverage_fraction=1.0 with tiny separation has only 1 unique subset; n_variants=5 relaxes once.
    relax_calls: list[int] = []
    monkeypatch.setattr(
        "metalsurfer.surface_prep._surfaces._relax_slab_structure",
        lambda atoms, *_a, **_k: (relax_calls.append(len(atoms)), atoms)[1],
    )
    with _scratch(tmp_path) as tmpdir:
        deposit_adatoms(
            slab,
            "H",
            coverage_fraction=1.0,
            min_adatom_separation=0.1,
            calculator=StubCalculator(energy=-1.0),
            n_variants=5,
            relaxation_mode="ionic_only",
            results_dir=tmpdir,
            config=AdsorptionConfig(),
        )
    assert len(relax_calls) == 1


def test_ensure_slab_z_alignment_left_handed_cell_vacuum_warning(caplog):
    slab = make_slab()
    pos = slab.get_positions()
    pos[:, 2] -= float(np.min(pos[:, 2]))
    slab.set_positions(pos, apply_constraint=False)
    cell = slab.get_cell().copy()
    cell[2] = np.array([0.0, 0.0, float(np.max(pos[:, 2])) + 15.0])
    cell[0], cell[1] = cell[1].copy(), cell[0].copy()  # flip handedness
    slab.set_cell(cell)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        ensure_slab_z_alignment(slab, min_top_vacuum=5.0)
    assert not any("more vacuum below" in r.message for r in caplog.records)

    caplog.clear()
    inverted = slab.copy()
    inv_pos = inverted.get_positions()
    inv_pos[:, 2] += float(cell[2, 2]) - float(np.max(inv_pos[:, 2]))
    inverted.set_positions(inv_pos, apply_constraint=False)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        ensure_slab_z_alignment(inverted, min_top_vacuum=5.0)
    assert any("more vacuum below" in r.message for r in caplog.records)


def test_validate_substrate_and_alignment_reject_nan_positions():
    """Non-finite coordinates must raise GeometryValidationError, never pass silently."""
    slab = make_slab()
    pos = slab.get_positions()
    pos[0, 2] = float("nan")
    slab.set_positions(pos, apply_constraint=False)
    with pytest.raises(GeometryValidationError, match="non-finite"):
        ensure_slab_z_alignment(slab)
    with pytest.raises(GeometryValidationError, match="non-finite"):
        validate_substrate(slab, material_type="slab", config=AdsorptionConfig())


def test_create_slab_from_bulk_validates_miller_and_mode_upfront(monkeypatch):
    """Zero Miller indices and invalid relaxation mode fail before FairChem import."""
    from metalsurfer.surface_prep import _surfaces as surf_mod

    monkeypatch.setattr(
        surf_mod,
        "_import_fairchem_bulk_slab",
        lambda: pytest.fail("FairChem should not be imported before input validation"),
    )
    with pytest.raises(ValueError, match="all zeros"):
        create_slab_from_bulk(
            "mp-30",
            miller_indices=(0, 0, 0),
            material_type="slab",
            config=AdsorptionConfig(),
        )
    with pytest.raises(ValueError, match="relaxation"):
        create_slab_from_bulk(
            "mp-30",
            miller_indices=(1, 1, 1),
            material_type="slab",
            relaxation_mode="bogus_mode",  # type: ignore[arg-type]
            config=AdsorptionConfig(),
        )


def test_deposit_adatoms_forwards_binding_distance_threshold_as_void_max_distance(
    monkeypatch, tmp_path, caplog
):
    """deposit_adatoms passes config.binding_distance_threshold into site detection."""
    from metalsurfer.surface_prep import _surfaces as surf_mod

    seen: dict[str, object] = {}

    def _capture(*_args, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(surf_mod, "get_hollow_sites_for_adatoms", _capture)
    cfg = AdsorptionConfig(binding_distance_threshold=6.25)
    with pytest.raises(GeometryValidationError, match="No candidate hollow sites"):
        deposit_adatoms(
            Substrate(make_slab(), material_type="slab"),
            adatom_symbol="Sn",
            coverage_fraction=0.1,
            config=cfg,
            relaxation_mode="none",
            results_dir=str(tmp_path),
        )
    assert seen["void_max_distance"] == pytest.approx(6.25)

    # Non-finite cached energies must not win ranking; NaN conformers and bad params raise.
    bad_conf = Atoms("H2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0]])
    with pytest.raises(GeometryValidationError, match="non-finite"):
        surf_mod._molecule_diameter([bad_conf])
    with pytest.raises(ValueError, match="min_adatom_separation"):
        deposit_adatoms(
            Substrate(make_slab(), material_type="slab"),
            adatom_symbol="Sn",
            coverage_fraction=0.1,
            min_adatom_separation=-1.0,
            config=cfg,
            relaxation_mode="none",
            results_dir=str(tmp_path),
        )
    v_inf, v_ok = make_slab(), make_slab()
    for atoms, e in ((v_inf, float("-inf")), (v_ok, -2.0)):
        c = StubCalculator(energy=e)
        c.results = {"energy": e}
        atoms.calc = c
    best_e, best_at, _err = surf_mod._rank_alloy_variants(
        [v_inf, v_ok], calculator=StubCalculator(energy=-2.0)
    )
    assert best_at is not None and best_e == pytest.approx(-2.0)

    # Left-handed slab with atoms bottom-anchored along c=-20 (f_c=0.05 -> z=-1)
    # must NOT emit an inverted-vacuum warning.
    lh = Atoms(
        "Ru4",
        positions=[[0, 0, -1.0], [2, 0, -1.0], [0, 2, -1.0], [2, 2, -1.0]],
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, -20.0]],
        pbc=[True, True, False],
    )
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        aligned_lh = ensure_slab_z_alignment(lh)
    assert not any("more vacuum below" in r.message for r in caplog.records)
    assert float(aligned_lh.cell[2, 2]) > 0.0


def test_variant_batch_relaxation_and_torchsim_gate(monkeypatch):
    """Cover torchsim gate, empty/failing variant batch fallback, and 0D validation."""
    import metalsurfer.surface_prep._surfaces as surf_mod

    # 1. _can_relax_with_torchsim returns False on mode="none" or non-TorchSim calc.
    slab = make_slab()
    assert not surf_mod._can_relax_with_torchsim(
        [slab], StubCalculator(), mode="ionic_only"
    )
    assert not surf_mod._can_relax_with_torchsim(
        [], StubCalculator(), mode="ionic_only"
    )
    assert not surf_mod._can_relax_with_torchsim([slab], StubCalculator(), mode="none")

    # Empty candidate_variants returns [] without raising even with calculator+mode.
    assert (
        surf_mod._relax_variant_batch(
            [],
            calculator=StubCalculator(),
            mode="ionic_only",
            optimizer_name="lbfgs",
            fmax=0.05,
            steps=5,
            config=AdsorptionConfig(),
            context="empty_batch",
        )
        == []
    )

    # 2. _relax_variant_batch skips failing ASE variants and raises when all fail.
    v1, v2 = make_slab(), make_slab()
    calls = {"n": 0}

    def _flaky_relax(variant, *_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OptimizationError("variant 0 diverged")
        return variant

    monkeypatch.setattr(surf_mod, "_relax_slab_structure", _flaky_relax)
    kept = surf_mod._relax_variant_batch(
        [v1, v2],
        calculator=StubCalculator(),
        mode="ionic_only",
        optimizer_name="bfgs",
        fmax=0.05,
        steps=5,
        config=AdsorptionConfig(),
        context="deposit_adatoms",
    )
    assert len(kept) == 1

    monkeypatch.setattr(
        surf_mod,
        "_relax_slab_structure",
        lambda *_a, **_k: (_ for _ in ()).throw(OptimizationError("boom")),
    )
    with pytest.raises(OptimizationError, match="failed for all 2 variants"):
        surf_mod._relax_variant_batch(
            [v1, v2],
            calculator=StubCalculator(),
            mode="ionic_only",
            optimizer_name="bfgs",
            fmax=0.05,
            steps=5,
            config=AdsorptionConfig(),
            context="deposit_adatoms",
        )

    # TorchSim batch path: skips None entries and raises when every entry is None.
    monkeypatch.setattr(surf_mod, "_can_relax_with_torchsim", lambda *_a, **_k: True)
    monkeypatch.setattr(
        surf_mod, "_relax_structures_with_torchsim", lambda *_a, **_k: [None, v2]
    )
    ts_kept = surf_mod._relax_variant_batch(
        [v1, v2],
        calculator=StubCalculator(),
        mode="ionic_only",
        optimizer_name="bfgs",
        fmax=0.05,
        steps=5,
        config=AdsorptionConfig(),
        context="deposit_adatoms",
    )
    assert ts_kept == [v2]

    monkeypatch.setattr(
        surf_mod, "_relax_structures_with_torchsim", lambda *_a, **_k: [None, None]
    )
    with pytest.raises(OptimizationError, match="failed for all 2 variants"):
        surf_mod._relax_variant_batch(
            [v1, v2],
            calculator=StubCalculator(),
            mode="ionic_only",
            optimizer_name="bfgs",
            fmax=0.05,
            steps=5,
            config=AdsorptionConfig(),
            context="deposit_adatoms",
        )


def test_porous_deposit_adatoms_rank_alloy_and_null_results_guards(monkeypatch):
    """Porous void adatoms stay at pore center; _rank_alloy_variants & cache guards."""
    from metalsurfer.placement.site_types import Site
    from metalsurfer.surface_prep import _surfaces as surf_mod

    # 1. Porous void/pore adatoms must not be offset +adsorption_height along +z.
    cage = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    pore_xyz = np.array([2.5, 2.5, 2.5])
    pore_site = Site(
        xyz=pore_xyz,
        normal=np.zeros(3),
        site_type="pore",
        slab_indices=(0,),
        material_type="porous",
        site_source="voronoi",
        env_fingerprint=(("Si",), (), 0),
        kind="void",
    )
    monkeypatch.setattr(
        surf_mod, "get_hollow_sites_for_adatoms", lambda *_a, **_k: [pore_site]
    )
    deposited = deposit_adatoms(
        Substrate(cage, material_type="porous"),
        "Cu",
        coverage_fraction=1.0,
        calculator=None,
        adsorption_height=1.8,
        n_variants=1,
        relaxation_mode="none",
        config=AdsorptionConfig(),
    )
    np.testing.assert_allclose(deposited.atoms.positions[-1], pore_xyz, atol=1e-9)

    # 2. _rank_alloy_variants re-raises OptimizationError instead of falling back.
    from metalsurfer import optimization as opt_mod

    class _FakeTSCalc:
        _model = object()

    monkeypatch.setattr(
        opt_mod,
        "batch_static",
        lambda *_a, **_k: (_ for _ in ()).throw(OptimizationError("boom")),
    )
    with pytest.raises(OptimizationError, match="boom"):
        surf_mod._rank_alloy_variants(
            [cage],
            calculator=_FakeTSCalc(),
            config=AdsorptionConfig(),
            context="Alloy variant",
        )

    # 3. _has_valid_cached_energy handles calc.results = None cleanly.
    class _NullResultsCalc:
        results = None

        def check_state(self, _atoms):
            return []

    probe = cage.copy()
    probe.calc = _NullResultsCalc()
    assert surf_mod._has_valid_cached_energy(probe) is False


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_nonfinite_cell_rejected_by_alignment_and_fallback_in_geom_pbc(bad_val):
    """Non-finite cells raise in ensure_slab_z_alignment and fall back cleanly in _geom_pbc."""
    from metalsurfer._geom_pbc import _slab_ortho_basis, slab_normal

    slab = make_slab(nx=2, ny=2, n_layers=1)
    bad_cell = np.asarray(slab.get_cell(), dtype=float).copy()
    bad_cell[0, 0] = bad_val
    slab.set_cell(bad_cell, scale_atoms=False)

    with pytest.raises(GeometryValidationError, match="non-finite cell"):
        ensure_slab_z_alignment(slab)

    np.testing.assert_allclose(slab_normal(bad_cell), [0.0, 0.0, 1.0])
    basis = _slab_ortho_basis(bad_cell)
    assert basis.shape == (2, 3) and np.all(np.isfinite(basis))
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)


def test_substitute_alloy_validation_pbc_propagation_and_nonfinite_post_energy(
    monkeypatch, tmp_path
):
    """substitute_alloy validates mode at fraction=0, propagates 0D ValueError, rejects NaN post_energy."""
    from .conftest import make_nanoparticle

    slab = Substrate(make_slab(symbol="Ru"), material_type="slab")
    with pytest.raises(ValueError, match="relaxation_mode"):
        substitute_alloy(
            slab,
            "Ru",
            "Cu",
            guest_fraction=0.0,
            relaxation_mode="bogus",  # type: ignore[arg-type]
            config=AdsorptionConfig(),
            results_dir=str(tmp_path),
        )

    np_sub = Substrate(make_nanoparticle(), material_type="nanoparticle")
    with pytest.raises(ValueError, match="non-periodic") as exc_info:
        substitute_alloy(
            np_sub,
            "Au",
            "Cu",
            guest_fraction=0.25,
            calculator=StubCalculator(energy=-1.0),
            n_variants=1,
            relax=True,
            relaxation_mode="full",
            config=AdsorptionConfig(),
            results_dir=str(tmp_path),
        )
    assert not isinstance(exc_info.value, OptimizationError)

    calls = {"n": 0}

    def _nan_after_rank(_atoms):
        calls["n"] += 1
        return -1.0 if calls["n"] == 1 else float("nan")

    monkeypatch.setattr(
        "metalsurfer.surface_prep._surfaces._relax_slab_structure",
        lambda atoms, *_a, **_k: atoms,
    )
    with pytest.raises(OptimizationError, match="non-finite post-relax energy"):
        substitute_alloy(
            slab,
            "Ru",
            "Cu",
            guest_fraction=0.25,
            calculator=StubCalculator(energy_fn=_nan_after_rank),
            n_variants=1,
            relax=True,
            relaxation_mode="ionic_only",
            config=AdsorptionConfig(),
            results_dir=str(tmp_path),
        )
