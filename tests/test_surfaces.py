"""Tests for surface creation, alloy substitution, and adatom deposition."""

import logging
import os
import sys
import types
from contextlib import contextmanager

import ase.io
import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

from metalsurfer._geom_pbc import (
    _slab_ortho_basis,
    reciprocal_plane_spacings,
    slab_normal,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.exceptions import (
    DependencyMissingError,
    GeometryValidationError,
    OptimizationError,
)
from metalsurfer.placement.site_enumeration import (
    _get_hollow_sites_for_adatoms,
    enumeration_options_from_config,
)
from metalsurfer.surface_prep import (
    Substrate,
    apply_surface_constraints,
    create_slab_from_atoms,
    create_slab_from_bulk,
    deposit_adatoms,
    ensure_slab_z_alignment,
    substitute_alloy,
    validate_substrate,
)
from metalsurfer.surface_prep import (
    _surfaces as surf_mod,
)
from metalsurfer.surface_prep._surfaces import (
    DEFAULT_SLAB_TOP_VACUUM_ANG,
    _auto_resize_substrate_for_molecule,
    _minimum_repeats,
    _molecule_diameter,
    _relax_slab_structure,
    accept_substrate_for_api,
)

from .conftest import (
    StubCalculator,
    make_nanoparticle,
    make_slab,
    make_substrate,
    make_water,
)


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
            result = self._run(
                slab,
                fraction=self._OUTPUT_FRACTION,
                config=self._default_config(),
                results_dir=tmpdir,
            )
            xyz_path = os.path.join(tmpdir, self._OUTPUT_XYZ)
            assert os.path.exists(xyz_path)
            assert not os.path.exists(os.path.join(tmpdir, self._OUTPUT_POSCAR))
            written = ase.io.read(xyz_path)
            assert len(written) == len(result.atoms)
            assert written.get_chemical_symbols() == result.atoms.get_chemical_symbols()

    def test_writes_poscar_when_enabled(self, tmp_path):
        slab = self._make_substrate()
        with _scratch(tmp_path) as tmpdir:
            result = self._run(
                slab,
                fraction=self._OUTPUT_FRACTION,
                config=self._vasp_config(),
                results_dir=tmpdir,
            )
            poscar_path = os.path.join(tmpdir, self._OUTPUT_POSCAR)
            assert os.path.exists(poscar_path)
            written = ase.io.read(poscar_path, format="vasp")
            assert len(written) == len(result.atoms)
            assert written.get_chemical_symbols() == result.atoms.get_chemical_symbols()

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

    @pytest.mark.parametrize("align", [True, False])
    def test_create_slab_from_atoms_align_flag(self, align):
        centered = fcc111("Al", size=(2, 2, 2), vacuum=7.0)
        z_min_before = float(np.min(centered.get_positions()[:, 2]))
        container = create_slab_from_atoms(centered, material_type="slab", align=align)
        expected = 0.0 if align else z_min_before
        assert float(np.min(container.atoms.get_positions()[:, 2])) == pytest.approx(
            expected
        )

    def test_ensure_slab_z_alignment_with_fixatoms_constraint(self):
        atoms = make_slab(n_layers=2)
        z_min_before = float(np.min(atoms.get_positions()[:, 2]))
        assert z_min_before == pytest.approx(0.0)
        atoms.set_positions(
            atoms.get_positions() + np.array([0.0, 0.0, 5.0]), apply_constraint=False
        )
        atoms.set_constraint(FixAtoms(indices=list(range(len(atoms)))))
        aligned = ensure_slab_z_alignment(atoms)
        assert float(np.min(aligned.get_positions()[:, 2])) == pytest.approx(0.0)

    @staticmethod
    def _from_bulk(tmp_path, **overrides):
        defaults = dict(
            bulk_id="mp-23",
            miller_indices=(1, 1, 1),
            supercell=(1, 1, 1),
            results_dir=str(tmp_path),
            relaxation_mode="none",
            material_type="slab",
            config=AdsorptionConfig(),
        )
        defaults.update(overrides)
        return create_slab_from_bulk(**defaults)

    def test_create_slab_from_bulk_applies_alignment(self, monkeypatch, tmp_path):
        _install_fake_fairchem_oc(
            monkeypatch,
            slab_factory=lambda _b, _m: [
                types.SimpleNamespace(atoms=fcc111("Al", size=(2, 2, 2), vacuum=8.0))
            ],
        )
        slab = self._from_bulk(tmp_path, bulk_id="mp-33", miller_indices=(0, 0, 1))
        assert float(np.min(slab.atoms.get_positions()[:, 2])) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("bulk_override", "slab_factory", "call_kw", "exc_cls", "match"),
        [
            (
                None,
                lambda _b, _m: [],
                {},
                GeometryValidationError,
                "No slabs were generated",
            ),
            (
                "mp-999-random-fallback",
                lambda _b, _m: pytest.fail("must not be called after src-id mismatch"),
                {"bulk_id": "mp-2657", "miller_indices": (1, 1, 0)},
                GeometryValidationError,
                "not found in the FairChem",
            ),
            (
                None,
                lambda _b, _m: pytest.fail(
                    "must fail missing calculator before cleavage"
                ),
                {"relaxation_mode": "full"},
                ValueError,
                "requires a calculator",
            ),
        ],
        ids=["empty_candidates", "missing_src_id", "relax_needs_calculator"],
    )
    def test_create_slab_from_bulk_error_guards(
        self,
        monkeypatch,
        tmp_path,
        bulk_override,
        slab_factory,
        call_kw,
        exc_cls,
        match,
    ):
        _install_fake_fairchem_oc(
            monkeypatch, bulk_src_id_override=bulk_override, slab_factory=slab_factory
        )
        with pytest.raises(exc_cls, match=match):
            self._from_bulk(tmp_path, **call_kw)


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
        if "calculator" not in kwargs and "relaxation_mode" not in kwargs:
            kwargs["relaxation_mode"] = "none"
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
                relaxation_mode="none",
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
                relaxation_mode="ionic_only",
                calculator=StubCalculator(energy=0.0),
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
                relaxation_mode="none",
                calculator=calc,
                n_variants=2,
                results_dir=tmpdir,
                config=cfg,
            )
        assert exc_info.value.__cause__ is batch_err
        assert seen_configs == [cfg]

    def test_ranking_all_nan_batch_raises_without_serial_re_evaluation(
        self, monkeypatch, tmp_path
    ):
        slab = self._make_substrate()
        calc = StubCalculator(energy=-3.5)
        calc._model = object()
        monkeypatch.setattr(
            "metalsurfer.optimization.batch_static",
            lambda variants, *_a, **_k: [(float("nan"), None) for _ in variants],
        )
        with (
            _scratch(tmp_path) as tmpdir,
            pytest.raises(GeometryValidationError, match="alloy slab variant"),
        ):
            substitute_alloy(
                slab,
                "Ru",
                "Cu",
                guest_fraction=0.5,
                relaxation_mode="none",
                calculator=calc,
                n_variants=1,
                results_dir=tmpdir,
                config=AdsorptionConfig(),
            )
        assert calc.calls == 0


# ---------------------------------------------------------------------------
# _relax_slab_structure constraint restoration
# ---------------------------------------------------------------------------


def test_relax_slab_structure_restores_caller_constraints():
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
                GeometryValidationError, match="No candidate hollow sites found"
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

        from metalsurfer.placement.cutoffs import radius_for_symbol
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
        assert min_sep >= 2.0 * float(radius_for_symbol("Sn", "covalent")) - 1e-6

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
            material_type=None,
        ):
            _ = optimizer_name, config, material_type
            calls.append((mode, int(steps), len(atoms)))
            return atoms

        monkeypatch.setattr(
            "metalsurfer.surface_prep._surfaces._relax_slab_ase_single", _fake_relax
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
                relaxation_mode="none",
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
    @pytest.mark.parametrize(
        ("conformers", "expected"),
        [
            ([], 0.0),
            ([Atoms("C", positions=[[0, 0, 0]])], 0.0),
            ([Atoms("O2", positions=[[0, 0, 0], [1.21, 0, 0]])], 1.21),
            (
                [
                    Atoms("O2", positions=[[0, 0, 0], [1.0, 0, 0]]),
                    Atoms("O2", positions=[[0, 0, 0], [3.0, 0, 0]]),
                ],
                3.0,
            ),
            ([make_water()], float(np.hypot(1.20, 0.93))),
        ],
        ids=["empty", "single_atom", "diatomic", "max_across_conformers", "water"],
    )
    def test_molecule_diameter_cases(self, conformers, expected):
        assert _molecule_diameter(conformers) == pytest.approx(expected, abs=1e-6)


class TestMinimumRepeats:
    @pytest.mark.parametrize(
        ("cell", "diameter", "expected"),
        [
            ([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0]], 3.0, (1, 1, 1)),
            ([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]], 3.0, (3, 3, 1)),
            ([[15.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]], 3.0, (1, 3, 1)),
            ([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]], 0.0, (1, 1, 1)),
        ],
    )
    def test_orthogonal_cells(self, cell, diameter, expected):
        assert (
            _minimum_repeats(
                np.array(cell),
                molecule_diameter=diameter,
                min_separation=8.0,
                material_type="slab",
            )
            == expected
        )

    def test_skewed_cell_expansion(self):
        cell = np.array([[4.0, 0.0, 0.0], [2.0, 3.46, 0.0], [0.0, 0.0, 20.0]])
        nx, ny, nz = _minimum_repeats(
            cell, molecule_diameter=2.0, min_separation=8.0, material_type="slab"
        )
        spacings = reciprocal_plane_spacings(cell[:2])
        assert nx >= 1 and ny >= 1 and nz == 1
        assert nx * spacings[0] >= 10.0
        assert ny * spacings[1] >= 10.0

    def test_degenerate_cell_raises(self):
        cell = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0]])
        with pytest.raises(GeometryValidationError, match="degenerate"):
            _minimum_repeats(
                cell, molecule_diameter=3.0, min_separation=8.0, material_type="slab"
            )


# ---------------------------------------------------------------------------
# validate_substrate
# ---------------------------------------------------------------------------


class TestValidateSubstrate:
    def test_accepts_prepared_slab(self):
        slab = make_slab()
        assert (
            validate_substrate(slab, material_type="slab", config=AdsorptionConfig())
            is None
        )
        assert list(slab.get_pbc()) == [True, True, False]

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
            GeometryValidationError,
            match=r"In-plane periodic.*resize_substrate_for_molecule",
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
        result, was_resized = _auto_resize_substrate_for_molecule(
            slab, [make_water()], min_separation=8.0
        )
        assert not was_resized and len(result.atoms) == len(slab.atoms)

    def test_resize_expands_without_mutating_and_preserves_pbc(self):
        slab, mols = self._small_ru_slab_and_mol(pbc=[True, True, True])
        original_len = len(slab.atoms)
        result, was_resized = _auto_resize_substrate_for_molecule(
            slab, mols, min_separation=8.0
        )
        assert was_resized and len(slab.atoms) == original_len
        assert len(result.atoms) > original_len
        assert list(result.atoms.get_pbc()) == [True, True, True]
        new_cell = np.array(result.atoms.get_cell())
        assert float(np.min(reciprocal_plane_spacings(new_cell[:2]))) >= 5.0 + 8.0


def test_deposit_adatoms_height_follows_tilted_slab_normal(tmp_path):
    """Adatom offset must follow tilted slab normal, not Cartesian +z."""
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
    n_hat = slab_normal(np.asarray(result.atoms.get_cell(), dtype=float))
    assert abs(float(np.dot(n_hat, [0.0, 0.0, 1.0]))) < 0.95
    base_pos = result.atoms.get_positions()[:n_base]
    base_h = base_pos @ n_hat
    top_h = float(np.max(base_h))
    hollow_sites = _get_hollow_sites_for_adatoms(
        atoms,
        config,
        material_type="slab",
        top_layer_tolerance=config.top_layer_tolerance,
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
    from ase.constraints import FixBondLengths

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
        relaxation_mode="ionic_only",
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

    np_sub = Substrate(make_nanoparticle(), material_type="nanoparticle")
    big_mol = Atoms("C2", positions=[[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]])
    resized_np, was_resized_np = _auto_resize_substrate_for_molecule(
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
    resized_porous, was_resized_porous = _auto_resize_substrate_for_molecule(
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
    cfg = AdsorptionConfig()
    with pytest.raises(TypeError, match="Substrate"):
        accept_substrate_for_api(make_slab(), config=cfg)

    sub = Substrate(make_slab(), material_type="slab", finalized=True)
    assert accept_substrate_for_api(sub, config=cfg) is sub


def test_surface_prep_torchsim_relaxation_and_batched_deposit_adatoms(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """TorchSim-backed calculator routes ionic_only & deposit_adatoms through one batch."""
    from ase.constraints import FixBondLengths

    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.surface_prep._surfaces import _can_relax_with_torchsim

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
            (at.copy(), -10.0 - 0.5 * idx, np.zeros((len(at), 3)), None)
            for idx, at in enumerate(items)
        ]

    monkeypatch.setattr(
        "metalsurfer.optimization.relax_structures_batched",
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
    bad_settings: list[tuple[dict[str, object], str]] = [
        ({"relaxation_mode": "bogus"}, "relaxation_mode"),
        ({"relaxation_optimizer": "sgd"}, "relaxation_optimizer"),
        *[
            ({"relaxation_fmax": v}, "relaxation_fmax")
            for v in (0.0, -0.05, float("nan"), float("inf"), True)
        ],
        *[({"relaxation_steps": v}, "relaxation_steps") for v in (0, -5, True, 1.5)],
    ]
    for kwargs, match in bad_settings:
        with pytest.raises(ValueError, match=match):
            _resolve_slab_relaxation_settings(cfg, **kwargs)  # type: ignore[arg-type]

    slab = make_slab(nx=2, ny=2, n_layers=1)
    base_kw: dict[str, object] = {
        "mode": "ionic_only",
        "optimizer_name": "lbfgs",
        "fmax": 0.05,
        "steps": 5,
    }
    for override, match in (
        ({"mode": "bogus"}, "mode"),
        ({"optimizer_name": "sgd"}, "optimizer"),
        ({"fmax": 0.0}, "fmax"),
        ({"steps": 0}, "steps"),
    ):
        with pytest.raises(ValueError, match=match):
            _relax_slab_structure(slab, object(), **{**base_kw, **override})  # type: ignore[arg-type]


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
        "metalsurfer.surface_prep._surfaces._relax_slab_ase_single", _flaky_relax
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
        "metalsurfer.surface_prep._surfaces._relax_slab_ase_single",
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
            relaxation_mode="none",
            results_dir=tmpdir,
            config=AdsorptionConfig(),
        )
    assert len(scored_alloy) == 1

    # coverage_fraction=1.0 with tiny separation has only 1 unique subset; n_variants=5 relaxes once.
    relax_calls: list[int] = []
    monkeypatch.setattr(
        "metalsurfer.surface_prep._surfaces._relax_slab_ase_single",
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
    seen: dict[str, object] = {}

    def _capture(_slab, cfg_arg, **kwargs):
        seen["config"] = cfg_arg
        seen.update(kwargs)
        return []

    monkeypatch.setattr(surf_mod, "_get_hollow_sites_for_adatoms", _capture)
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
    assert isinstance(seen["config"], AdsorptionConfig)
    opts = enumeration_options_from_config(seen["config"], material_type="slab")
    assert opts.void_max_distance == pytest.approx(6.25)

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
    # must NOT emit an inverted-vacuum warning and restores right-handedness.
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
    lh_cell = np.asarray(aligned_lh.cell, dtype=float)
    assert float(np.linalg.det(lh_cell)) > 0.0
    assert float(np.dot(lh_cell[2], slab_normal(lh_cell))) > 0.0


def test_variant_batch_relaxation_and_torchsim_gate(monkeypatch):
    """Cover torchsim gate, empty/failing variant batch fallback, and 0D validation."""
    slab = make_slab()
    for variants, mode in (
        ([slab], "ionic_only"),
        ([], "ionic_only"),
        ([slab], "none"),
    ):
        assert not surf_mod._can_relax_with_torchsim(
            variants, StubCalculator(), mode=mode
        )

    def _run_batch(variants, *, context="deposit_adatoms"):
        relaxed, _, _ = surf_mod._relax_variant_batch(
            variants,
            calculator=StubCalculator(),
            mode="ionic_only",
            optimizer_name="bfgs",
            fmax=0.05,
            steps=5,
            config=AdsorptionConfig(),
            context=context,
        )
        return relaxed

    assert _run_batch([], context="empty_batch") == []

    v1, v2 = make_slab(), make_slab()
    calls = {"n": 0}

    def _flaky_relax(variant, *_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OptimizationError("variant 0 diverged")
        return variant

    monkeypatch.setattr(surf_mod, "_relax_slab_ase_single", _flaky_relax)
    assert len(_run_batch([v1, v2])) == 1

    monkeypatch.setattr(
        surf_mod,
        "_relax_slab_ase_single",
        lambda *_a, **_k: (_ for _ in ()).throw(OptimizationError("boom")),
    )
    with pytest.raises(OptimizationError, match="failed for all 2 variants"):
        _run_batch([v1, v2])

    monkeypatch.setattr(surf_mod, "_can_relax_with_torchsim", lambda *_a, **_k: True)
    monkeypatch.setattr(
        surf_mod, "_relax_structures_with_torchsim", lambda *_a, **_k: [None, v2]
    )
    assert _run_batch([v1, v2]) == [v2]

    monkeypatch.setattr(
        surf_mod, "_relax_structures_with_torchsim", lambda *_a, **_k: [None, None]
    )
    with pytest.raises(OptimizationError, match="failed for all 2 variants"):
        _run_batch([v1, v2])


def _porous_void_site(xyz: np.ndarray | list[float]):
    from metalsurfer.placement.site_types import Site

    return Site(
        xyz=np.asarray(xyz, dtype=float),
        normal=np.zeros(3),
        site_type="pore",
        slab_indices=(0,),
        material_type="porous",
        site_source="voronoi",
        env_fingerprint=(("Si",), (), 0),
        kind="void",
    )


def test_porous_deposit_adatoms_rank_alloy_and_null_results_guards(
    monkeypatch, tmp_path
):
    """Porous void adatoms stay at pore center; _rank_alloy_variants & cache guards."""
    # 1. Porous void/pore adatoms must not be offset +adsorption_height along +z.
    cage = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    pore_xyz = np.array([2.5, 2.5, 2.5])
    pore_site = _porous_void_site(pore_xyz)
    monkeypatch.setattr(
        surf_mod, "_get_hollow_sites_for_adatoms", lambda *_a, **_k: [pore_site]
    )
    deposited = deposit_adatoms(
        Substrate(cage, material_type="porous"),
        "Cu",
        coverage_fraction=1.0,
        calculator=None,
        adsorption_height=1.8,
        n_variants=1,
        relaxation_mode="none",
        results_dir=str(tmp_path),
        config=AdsorptionConfig(),
    )
    np.testing.assert_allclose(deposited.atoms.positions[-1], pore_xyz, atol=1e-9)

    # 2. _rank_alloy_variants re-raises OptimizationError instead of falling back.
    from metalsurfer import optimization as opt_mod

    monkeypatch.setattr(
        opt_mod,
        "batch_static",
        lambda *_a, **_k: (_ for _ in ()).throw(OptimizationError("boom")),
    )
    with pytest.raises(OptimizationError, match="boom"):
        surf_mod._rank_alloy_variants(
            [cage],
            calculator=types.SimpleNamespace(_model=object()),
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
def test_nonfinite_cell_rejected_by_alignment_and_geom_pbc(bad_val):
    """Non-finite cells raise GeometryValidationError in ensure_slab_z_alignment and _geom_pbc."""
    slab = make_slab(nx=2, ny=2, n_layers=1)
    bad_cell = np.asarray(slab.get_cell(), dtype=float).copy()
    bad_cell[0, 0] = bad_val
    slab.set_cell(bad_cell, scale_atoms=False)

    with pytest.raises(GeometryValidationError, match="non-finite cell"):
        ensure_slab_z_alignment(slab)

    with pytest.raises(GeometryValidationError, match="slab_normal"):
        slab_normal(bad_cell)
    with pytest.raises(GeometryValidationError, match="_slab_ortho_basis"):
        _slab_ortho_basis(bad_cell)


def test_substitute_alloy_validation_pbc_propagation_and_nonfinite_post_energy(
    monkeypatch, tmp_path
):
    """substitute_alloy validates mode at fraction=0, propagates 0D ValueError, rejects NaN post_energy."""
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
    with pytest.raises(ValueError, match="non-periodic"):
        substitute_alloy(
            np_sub,
            "Au",
            "Cu",
            guest_fraction=0.25,
            calculator=StubCalculator(energy=-1.0),
            n_variants=1,
            relaxation_mode="full",
            config=AdsorptionConfig(),
            results_dir=str(tmp_path),
        )

    # Ranking succeeds with finite energy, then post-ranking relaxation yields NaN energy.
    class _NanOnRelaxCalc(StubCalculator):
        def get_potential_energy(self, atoms=None, **_kwargs) -> float:
            self.calls += 1
            val = -1.0 if self.calls == 1 else float("nan")
            self.results = {"energy": val}
            return val

    with pytest.raises(OptimizationError, match="non-finite energy"):
        substitute_alloy(
            slab,
            "Ru",
            "Cu",
            guest_fraction=0.25,
            calculator=_NanOnRelaxCalc(),
            n_variants=1,
            relaxation_mode="ionic_only",
            relaxation_steps=1,
            config=AdsorptionConfig(),
            results_dir=str(tmp_path),
        )


def test_surface_prep_negative_c_all_frozen_tilted_2d_and_nonfinite_np(caplog):
    """Cover c_proj<0 inverted warning, all-frozen ionic_only, tilted 2D Voigt reject, and NaN NP guards."""
    from metalsurfer.surface_prep import (
        identify_relaxable_surface_indices,
        validate_substrate_conformer_sizing,
    )

    # 1. Negative c_proj inverted slab (atoms near z=-19 -> vacuum below along c) warns and aligns.
    inv_neg_c = Atoms(
        "Ru4",
        positions=[[0, 0, -19.0], [2, 0, -19.0], [0, 2, -19.0], [2, 2, -19.0]],
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, -20.0]],
        pbc=[True, True, False],
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        aligned = ensure_slab_z_alignment(inv_neg_c)
    assert any("more vacuum below" in r.message for r in caplog.records)
    assert float(aligned.cell[2, 2]) > 0.0
    assert float(np.min(aligned.get_positions()[:, 2])) == pytest.approx(0.0)

    # 2. All-frozen ionic_only relaxation emits a no-op warning.
    frozen_slab = make_slab(nx=2, ny=2, n_layers=1)
    frozen_slab.set_constraint(FixAtoms(indices=list(range(len(frozen_slab)))))
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        _relax_slab_structure(
            frozen_slab,
            StubCalculator(energy=-1.0),
            mode="ionic_only",
            optimizer_name="fire",
            fmax=0.1,
            steps=1,
        )
    assert any("atoms frozen" in r.message for r in caplog.records)

    # 3. Unaligned (tilted) 2D slab rejects 2D Voigt cell relaxation.
    tilted = make_slab(nx=2, ny=2, n_layers=1)
    theta = np.deg2rad(30.0)
    rot_y = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    tilted.set_cell(np.asarray(tilted.get_cell(), dtype=float) @ rot_y.T)
    tilted.set_positions(tilted.get_positions() @ rot_y.T)
    with pytest.raises(GeometryValidationError, match="aligned with z"):
        _relax_slab_structure(
            tilted,
            StubCalculator(energy=-1.0, stress=np.zeros(6)),
            mode="full",
            optimizer_name="fire",
            fmax=0.1,
            steps=1,
        )

    # 4. Non-finite NP positions (identify_relaxable_surface_indices) and
    # non-finite conformer on NP (validate_substrate_conformer_sizing) raise.
    bad_np = make_nanoparticle()
    bad_np.positions[0, 0] = float("nan")
    with pytest.raises(GeometryValidationError, match="non-finite"):
        identify_relaxable_surface_indices(bad_np, material_type="nanoparticle")
    bad_conf = Atoms("H2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.74]])
    with pytest.raises(GeometryValidationError, match="non-finite"):
        validate_substrate_conformer_sizing(
            Substrate(make_nanoparticle(), material_type="nanoparticle"),
            conformers=[bad_conf],
            config=AdsorptionConfig(),
        )


def test_ensure_slab_z_alignment_preserves_exposed_top_species_on_left_handed_slab():
    """Left-handed asymmetric Cu-bottom/Pt-top slab keeps Pt on top after alignment."""
    # Form 1: swapped a/b lattice vectors, +c = +z with vacuum above Pt.
    asym_ab = Atoms(
        "Cu4Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 0.0, 2.5],
            [2.0, 0.0, 2.5],
            [0.0, 2.0, 2.5],
            [2.0, 2.0, 2.5],
        ],
        cell=[[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, False],
    )
    aligned_ab = ensure_slab_z_alignment(asym_ab)
    cell_ab = np.asarray(aligned_ab.cell, dtype=float)
    n_ab = slab_normal(cell_ab)
    assert float(np.linalg.det(cell_ab)) > 0.0
    assert float(np.dot(cell_ab[2], n_ab)) > 0.0
    heights_ab = aligned_ab.get_positions() @ n_ab
    cu_h = heights_ab[:4]
    pt_h = heights_ab[4:]
    assert float(np.min(cu_h)) == pytest.approx(0.0)
    assert float(np.min(pt_h)) > float(np.max(cu_h))
    validate_substrate(aligned_ab, material_type="slab", config=AdsorptionConfig())

    # Form 2: standard a/b with c = [0, 0, -20], Cu near z=-1 and Pt exposed toward c=-20.
    asym_neg_c = Atoms(
        "Cu4Pt4",
        positions=[
            [0.0, 0.0, -1.0],
            [2.0, 0.0, -1.0],
            [0.0, 2.0, -1.0],
            [2.0, 2.0, -1.0],
            [0.0, 0.0, -3.5],
            [2.0, 0.0, -3.5],
            [0.0, 2.0, -3.5],
            [2.0, 2.0, -3.5],
        ],
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, -20.0]],
        pbc=[True, True, False],
    )
    aligned_neg_c = ensure_slab_z_alignment(asym_neg_c)
    cell_nc = np.asarray(aligned_neg_c.cell, dtype=float)
    n_nc = slab_normal(cell_nc)
    assert float(np.linalg.det(cell_nc)) > 0.0
    assert float(np.dot(cell_nc[2], n_nc)) > 0.0
    heights_nc = aligned_neg_c.get_positions() @ n_nc
    assert float(np.min(heights_nc[:4])) == pytest.approx(0.0)
    assert float(np.min(heights_nc[4:])) > float(np.max(heights_nc[:4]))
    validate_substrate(aligned_neg_c, material_type="slab", config=AdsorptionConfig())


def test_porous_small_cubic_cell_passes_validation_and_finalize_while_short_slab_fails():
    """3D porous frameworks (<18 A cubic, e.g. CHA/ZIF-8) must pass; short slabs must fail."""
    from metalsurfer.surface_prep import finalize_substrate

    porous_cell = 14.8
    porous = Atoms(
        "Si4O4",
        positions=[
            [0.0, 0.0, 0.0],
            [7.4, 0.0, 0.0],
            [0.0, 7.4, 0.0],
            [0.0, 0.0, 7.4],
            [3.7, 0.0, 0.0],
            [0.0, 3.7, 0.0],
            [0.0, 0.0, 3.7],
            [7.4, 7.4, 7.4],
        ],
        cell=[porous_cell, porous_cell, porous_cell],
        pbc=[True, True, True],
    )
    cfg = AdsorptionConfig()
    validate_substrate(porous, material_type="porous", config=cfg)

    water = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    resized, _ = _auto_resize_substrate_for_molecule(
        porous, [water], cfg.min_pbc_image_separation, material_type="porous"
    )
    finalized = finalize_substrate(resized, cfg, material_type="porous")
    assert finalized.finalized is True
    assert list(finalized.atoms.get_pbc()) == [True, True, True]

    short_slab = make_slab(nx=2, ny=2, n_layers=2)
    short_cell = short_slab.get_cell().array.copy()
    short_cell[2, 2] = 14.8
    short_slab.set_cell(short_cell, scale_atoms=False)
    with pytest.raises(GeometryValidationError, match="perpendicular c-spacing"):
        validate_substrate(short_slab, material_type="slab", config=cfg)


def test_deposit_adatoms_full_mode_stress_upgrade_skips_redundant_batch_static(
    monkeypatch, tmp_path
):
    """Upgrading a non-stress TorchSimCalculator in deposit_adatoms reuses relaxed energies."""
    from types import SimpleNamespace

    from metalsurfer.optimization import TorchSimCalculator

    cage = Atoms(
        "Si4",
        positions=[
            [0.0, 0.0, 0.0],
            [7.4, 0.0, 0.0],
            [0.0, 7.4, 0.0],
            [0.0, 0.0, 7.4],
        ],
        cell=[14.8, 14.8, 14.8],
        pbc=[True, True, True],
    )
    pore_sites = [
        _porous_void_site([3.7, 3.7, 3.7]),
        _porous_void_site([11.1, 11.1, 11.1]),
    ]
    monkeypatch.setattr(
        surf_mod, "_get_hollow_sites_for_adatoms", lambda *_a, **_k: pore_sites
    )

    non_stress_calc = TorchSimCalculator(
        SimpleNamespace(compute_stress=False, device="cpu"),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=False,
    )
    stress_model = SimpleNamespace(compute_stress=True, device="cpu")
    stress_calc = TorchSimCalculator(
        stress_model,
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )
    upgrade_calls = {"n": 0}

    def _fake_setup(*_a, **_k):
        upgrade_calls["n"] += 1
        return stress_calc, stress_model

    monkeypatch.setattr("metalsurfer.optimization.setup_single_model", _fake_setup)
    monkeypatch.setattr(
        "metalsurfer.optimization.relax_structures_batched",
        lambda structures, _model, **_k: [
            (at.copy(), -25.0 - idx, np.zeros((len(at), 3)), None)
            for idx, at in enumerate(structures)
        ],
    )
    monkeypatch.setattr(
        "metalsurfer.optimization.batch_static",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("upgraded stress calculator should not trigger batch_static")
        ),
    )

    deposited = deposit_adatoms(
        Substrate(cage, material_type="porous"),
        "Cu",
        coverage_fraction=0.5,
        calculator=non_stress_calc,
        n_variants=2,
        relaxation_mode="full",
        results_dir=str(tmp_path / "adatoms_stress_upgrade"),
        config=AdsorptionConfig(device="cpu", slab_relaxation_mode="full"),
    )
    assert upgrade_calls["n"] == 1
    assert isinstance(deposited.atoms.calc, TorchSimCalculator)
    assert deposited.atoms.calc._model is stress_model
    assert deposited.atoms.get_potential_energy() == pytest.approx(-26.0)


def test_surface_prep_input_validation_and_copy_safety():
    from metalsurfer.surface_prep import validate_substrate_conformer_sizing
    from metalsurfer.surface_prep._surfaces import _minimum_repeats

    with pytest.raises(ValueError, match="molecule_diameter"):
        _minimum_repeats(np.eye(3) * 10.0, float("nan"), 1.0, "slab")
    cfg = AdsorptionConfig()
    for mat_type in ("slab", "nanoparticle", "porous"):
        bad_mat = Atoms(
            "Cu",
            positions=[[0.0, 0.0, 0.0]],
            cell=[[float("nan"), 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            pbc=(mat_type == "porous")
            or ([True, True, False] if mat_type == "slab" else False),
        )
        with pytest.raises(GeometryValidationError, match="non-finite"):
            validate_substrate(bad_mat, material_type=mat_type, config=cfg)
    singular_np = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 0.0]],
        cell=[[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=False,
    )
    with pytest.raises(GeometryValidationError, match="singular"):
        validate_substrate(singular_np, material_type="nanoparticle", config=cfg)
    with pytest.raises(GeometryValidationError, match="no atoms"):
        validate_substrate_conformer_sizing(
            Substrate(Atoms(), material_type="nanoparticle"),
            conformers=[make_water()],
            config=cfg,
        )
    slab = make_slab()
    orig = slab.positions.copy()
    cloned = create_slab_from_atoms(slab, material_type="slab", align=False)
    cloned.atoms.positions[0, 0] += 99.0
    np.testing.assert_allclose(slab.positions, orig)


def test_centered_slab_with_adatoms_keeps_top_face_sign_and_freeze(tmp_path, caplog):
    from metalsurfer._geom_pbc import slab_vacuum_face_sign
    from metalsurfer.surface_prep.freeze import (
        identify_relaxable_surface_indices,
        max_frozen_substrate_displacement,
    )

    for vac in (6.0, 12.0):
        slab = fcc111("Cu", size=(3, 2, 4), vacuum=vac)
        slab.set_pbc([True, True, False])
        decorated = deposit_adatoms(
            Substrate(slab, material_type="slab"),
            "Sn",
            coverage_fraction=0.2,
            seed=1,
            relaxation_mode="none",
            results_dir=str(tmp_path),
            config=AdsorptionConfig(),
        )
        pos = decorated.atoms.get_positions()
        cell = np.asarray(decorated.atoms.get_cell(), dtype=float)
        assert slab_vacuum_face_sign(pos, cell) == 1.0
        free = set(
            identify_relaxable_surface_indices(
                decorated.atoms, material_type="slab", tolerance=0.5
            )
        )
        # Both adatom(s) and the top Cu layer stay free; bottom Cu layer stays frozen.
        assert len(decorated.atoms) - 1 in free
        assert 0 not in free
        assert len(free) >= 7
        with caplog.at_level(
            logging.WARNING, logger="metalsurfer.surface_prep._surfaces"
        ):
            caplog.clear()
            ensure_slab_z_alignment(decorated.atoms)
        assert not any("more vacuum below" in r.message for r in caplog.records)

    # Half-up rounding: 0.5 of 5 host atoms -> 3 (not banker's 2).
    five = Atoms(
        "Cu5",
        positions=[[i * 2.5, 0.0, 0.0] for i in range(5)],
        cell=[15.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    alloy = substitute_alloy(
        Substrate(five, material_type="slab"),
        "Cu",
        "Pt",
        guest_fraction=0.5,
        relaxation_mode="none",
        results_dir=str(tmp_path),
        config=AdsorptionConfig(),
    )
    assert alloy.atoms.get_chemical_symbols().count("Pt") == 3

    # Out-of-range frozen indices emit a warning instead of dropping silently.
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep.freeze"):
        caplog.clear()
        disp = max_frozen_substrate_displacement(five, five, frozen_indices=[0, 99])
    assert disp == pytest.approx(0.0)
    assert any("omitting 1 FixAtoms" in r.message for r in caplog.records)


def test_fairchem_import_bridge_and_ase_relax_error_paths(monkeypatch):
    """Cover _dependency_error_for_slab_import, _import_fairchem_bulk_slab bridge, and ASE relax error paths."""
    import builtins

    # 1. _dependency_error_for_slab_import maps pkg_resources vs generic errors.
    pkg_err = ImportError("boom")
    pkg_err.__cause__ = ModuleNotFoundError(
        "No module named 'pkg_resources'", name="pkg_resources"
    )
    mapped = surf_mod._dependency_error_for_slab_import(pkg_err)
    assert isinstance(mapped, DependencyMissingError) and "setuptools" in str(mapped)
    other = surf_mod._dependency_error_for_slab_import(ImportError("other failure"))
    assert "other failure" in str(other)

    # 2. _import_fairchem_bulk_slab bridges relocated download_large_files.
    fake_dlf = types.ModuleType("fairchem.core.common.download_large_files")
    fake_fairchem = types.ModuleType("fairchem")
    fake_fairchem.__path__ = []
    fake_core = types.ModuleType("fairchem.core")
    fake_core.__path__ = []
    fake_common = types.ModuleType("fairchem.core.common")
    fake_common.__path__ = []
    fake_common.download_large_files = fake_dlf  # type: ignore[attr-defined]
    fake_core.common = fake_common  # type: ignore[attr-defined]
    fake_fairchem.core = fake_core  # type: ignore[attr-defined]
    fake_oc_core = types.ModuleType("fairchem.data.oc.core")
    fake_oc_core.Bulk = object  # type: ignore[attr-defined]
    fake_oc_core.Slab = object  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "fairchem", fake_fairchem)
    monkeypatch.setitem(sys.modules, "fairchem.core", fake_core)
    monkeypatch.setitem(sys.modules, "fairchem.core.common", fake_common)
    monkeypatch.setitem(
        sys.modules, "fairchem.core.common.download_large_files", fake_dlf
    )
    for _tmp_key in (
        "fairchem.core.scripts",
        "fairchem.core.scripts.download_large_files",
    ):
        monkeypatch.setitem(sys.modules, _tmp_key, None)
        sys.modules.pop(_tmp_key, None)

    real_import = builtins.__import__
    attempts = {"n": 0}

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "fairchem.data.oc.core":
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ImportError("cannot import name 'download_large_files'")
            return fake_oc_core
        if name == "fairchem.core.scripts":
            raise ModuleNotFoundError("No module named 'fairchem.core.scripts'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    bulk_cls, slab_cls = surf_mod._import_fairchem_bulk_slab()
    assert bulk_cls is object and slab_cls is object

    # 3. _relax_slab_structure ASE error paths: RuntimeError -> OptimizationError & NaN energy.
    slab = make_slab(nx=2, ny=2, n_layers=2)
    slab.set_constraint()

    with pytest.raises(OptimizationError, match="scf failed"):
        _relax_slab_structure(
            slab,
            StubCalculator(fail_exc=RuntimeError("scf failed")),
            mode="ionic_only",
            optimizer_name="fire",
            fmax=0.05,
            steps=2,
            material_type="slab",
        )

    nan_calc = StubCalculator(energy=float("nan"))
    nan_calc.results = {"energy": float("nan")}
    with pytest.raises(OptimizationError, match="non-finite energy"):
        _relax_slab_structure(
            slab,
            nan_calc,
            mode="ionic_only",
            optimizer_name="fire",
            fmax=0.05,
            steps=1,
            material_type="slab",
        )


def test_substitute_alloy_top_layer_fraction_and_create_slab_from_bulk_relax(
    monkeypatch, tmp_path
):
    """Cover enforce_top_layer_fraction=True and create_slab_from_bulk ionic relaxation."""
    base = make_slab(symbol="Cu", nx=2, ny=2, n_layers=3)
    cfg = AdsorptionConfig(slab_relaxation_mode="ionic_only", slab_relaxation_steps=1)
    alloy = substitute_alloy(
        base,
        host_symbol="Cu",
        guest_symbol="Au",
        guest_fraction=0.5,
        relaxation_mode="none",
        config=cfg,
        enforce_top_layer_fraction=True,
        seed=0,
        material_type="slab",
    )
    assert alloy.atoms.get_chemical_symbols().count("Au") == 6

    _install_fake_fairchem_oc(
        monkeypatch,
        slab_factory=lambda _b, _m: [
            types.SimpleNamespace(atoms=make_slab(symbol="Cu", nx=2, ny=2, n_layers=2))
        ],
    )
    out = surf_mod.create_slab_from_bulk(
        bulk_id="mp-30",
        miller_indices=(1, 1, 1),
        calculator=StubCalculator(energy=-1.0),
        config=cfg,
        material_type="slab",
        results_dir=str(tmp_path),
    )
    assert len(out.atoms) > 0
    assert (tmp_path / "clean_slab.xyz").exists()


def test_create_slab_from_bulk_termination_index_warning_and_none_guards(
    monkeypatch, caplog, tmp_path
):
    """termination_index selects termination, validates bounds, warns, and guards None args."""
    s0 = types.SimpleNamespace(atoms=fcc111("Al", size=(2, 2, 2), vacuum=6.0))
    s1 = types.SimpleNamespace(atoms=fcc111("Cu", size=(2, 2, 2), vacuum=6.0))
    _install_fake_fairchem_oc(monkeypatch, slab_factory=lambda _b, _m: [s0, s1])
    cfg = AdsorptionConfig()

    # None miller_indices / supercell raise ValueError (not AssertionError).
    with pytest.raises(ValueError, match="miller_indices must not be None"):
        create_slab_from_bulk(
            "mp-134",
            miller_indices=None,  # type: ignore[arg-type]
            supercell=(1, 1, 1),
            results_dir=str(tmp_path),
            material_type="slab",
            relaxation_mode="none",
            config=cfg,
        )
    with pytest.raises(ValueError, match="supercell must not be None"):
        create_slab_from_bulk(
            "mp-134",
            miller_indices=(1, 1, 1),
            supercell=None,  # type: ignore[arg-type]
            results_dir=str(tmp_path),
            material_type="slab",
            relaxation_mode="none",
            config=cfg,
        )

    # Invalid termination_index raises ValueError.
    for bad_idx in (-1, 2, True):
        with pytest.raises(ValueError, match="termination_index"):
            create_slab_from_bulk(
                "mp-134",
                miller_indices=(1, 1, 1),
                supercell=(1, 1, 1),
                results_dir=str(tmp_path),
                material_type="slab",
                relaxation_mode="none",
                config=cfg,
                termination_index=bad_idx,  # type: ignore[arg-type]
            )

    # Valid termination_index=1 selects s1 and emits a WARNING.
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        sub = create_slab_from_bulk(
            "mp-134",
            miller_indices=(1, 1, 1),
            supercell=(1, 1, 1),
            results_dir=str(tmp_path),
            material_type="slab",
            relaxation_mode="none",
            config=cfg,
            termination_index=1,
        )
    assert set(sub.atoms.get_chemical_symbols()) == {"Cu"}
    assert any(
        r.levelno == logging.WARNING and "2 slab terminations" in r.getMessage()
        for r in caplog.records
    )


def test_deposit_adatoms_rounds_to_zero_raises_and_clash_logs_clear(caplog, tmp_path):
    """Tiny positive coverage_fraction rounding to 0 raises ValueError; logs report ratios."""
    slab = Substrate(make_slab(nx=2, ny=2, n_layers=3), material_type="slab")
    cfg = AdsorptionConfig(slab_relaxation_mode="none")

    with pytest.raises(ValueError, match="rounds to 0 adatoms"):
        deposit_adatoms(
            slab,
            "Sn",
            coverage_fraction=1e-4,
            config=cfg,
            results_dir=str(tmp_path),
        )

    # High coverage + large min_adatom_separation triggers clash loss warning & accurate logs.
    big_slab = Substrate(make_slab(nx=3, ny=3, n_layers=3), material_type="slab")
    with caplog.at_level(logging.INFO, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        res = deposit_adatoms(
            big_slab,
            "Sn",
            coverage_fraction=1.0,
            min_adatom_separation=6.0,
            seed=0,
            config=cfg,
            results_dir=str(tmp_path),
        )
    n_placed = len(res.atoms) - len(big_slab.atoms)
    assert n_placed >= 1
    msgs = [r.getMessage() for r in caplog.records]
    assert any(
        r.levelno == logging.WARNING and "min_adatom_separation=" in r.getMessage()
        for r in caplog.records
    )
    assert any(f"placing {n_placed}/" in m and "target " in m for m in msgs)
    assert any(f"{n_placed}/" in m and "achieved; target " in m for m in msgs)


def test_ensure_stress_calculator_falsy_and_minimum_repeats_porous_vs_slab():
    """Falsy _compute_stress triggers stress check; _minimum_repeats branches cleanly."""
    from metalsurfer.surface_prep._surfaces import (
        _ensure_stress_calculator,
        _minimum_repeats,
    )

    # Non-TorchSim calc with falsy _compute_stress=0 still enters guard cleanly (returns calc).
    stub = StubCalculator(energy=0.0)
    stub._compute_stress = 0  # type: ignore[attr-defined]
    assert (
        _ensure_stress_calculator(stub, mode="full", config=AdsorptionConfig()) is stub
    )

    cell = np.diag([4.0, 5.0, 6.0])
    assert _minimum_repeats(cell, 2.0, 6.0, "slab") == (2, 2, 1)
    assert _minimum_repeats(cell, 2.0, 6.0, "porous") == (2, 2, 2)


def test_relax_structures_with_torchsim_forwards_precomputed_stress(monkeypatch):
    """_relax_structures_with_torchsim calls relax_structures_batched and caches stress."""
    from types import SimpleNamespace

    from metalsurfer.optimization import TorchSimCalculator
    from metalsurfer.surface_prep._surfaces import _relax_structures_with_torchsim

    slab = make_slab()
    expected_stress = np.array([0.1, -0.2, 0.3, 0.01, -0.02, 0.03], dtype=float)
    ts_calc = TorchSimCalculator(
        SimpleNamespace(compute_stress=True, device="cpu"),
        model_name="uma-s-1p1",
        device="cpu",
        task_name="oc20",
        compute_stress=True,
    )

    calls: list[int] = []

    def _fake_relax(structures, _ts_model, **_kwargs):
        items = list(structures)
        calls.append(len(items))
        return [
            (at.copy(), -12.5, np.zeros((len(at), 3)), expected_stress.copy())
            for at in items
        ]

    monkeypatch.setattr(
        "metalsurfer.optimization.relax_structures_batched", _fake_relax
    )

    relaxed_list = _relax_structures_with_torchsim(
        [slab],
        ts_calc,
        mode="full",
        optimizer_name="lbfgs",
        fmax=0.05,
        steps=5,
        config=AdsorptionConfig(device="cpu", slab_relaxation_mode="full"),
        material_type="slab",
    )
    assert calls == [1]
    assert len(relaxed_list) == 1 and relaxed_list[0] is not None
    relaxed = relaxed_list[0]
    assert isinstance(relaxed.calc, TorchSimCalculator)
    assert np.allclose(relaxed.get_stress(), expected_stress)


def test_deposit_adatoms_shortfall_warns_at_most_once_across_variants(tmp_path, caplog):
    """Shortfall warning is emitted once per call, not once per variant."""
    slab = make_slab(nx=3, ny=3)
    stub = StubCalculator(energy=-10.0)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        deposit_adatoms(
            Substrate(slab, material_type="slab"),
            "Au",
            coverage_fraction=0.9,
            calculator=stub,
            n_variants=4,
            min_adatom_separation=6.0,
            relaxation_mode="none",
            results_dir=str(tmp_path / "shortfall_once"),
            config=AdsorptionConfig(device="cpu", slab_relaxation_mode="none"),
        )
    shortfall_warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "min_adatom_separation" in r.getMessage()
    ]
    assert len(shortfall_warnings) == 1


def _z_energy_calc(e_low: float, e_high: float) -> StubCalculator:
    class _Calc(StubCalculator):
        def get_potential_energy(self, atoms=None, **_kwargs) -> float:
            self.calls += 1
            z0 = float(atoms.positions[0, 2]) if atoms is not None else 0.0
            val = e_low if z0 < 0.1 else e_high
            self.results = {"energy": val}
            return val

    return _Calc()


def test_multi_variant_ase_ranking_avoids_aliased_stale_calculators(monkeypatch):
    """Multi-variant ASE relaxation detaches shared mutable calc; Branch 2 rejects aliased calcs."""
    from metalsurfer.optimization import TorchSimCalculator

    v0 = make_slab(symbol="Cu", nx=2, ny=2, n_layers=1)
    v1 = v0.copy()
    v1.positions[0, 2] += 0.25

    # 1. _relax_variant_batch detaches shared plain ASE calculator across multiple variants,
    #    and _rank_alloy_variants picks v0 (-5.0) without attaching stale v1 (-1.0) calc.
    shared_calc = _z_energy_calc(-5.0, -1.0)
    relaxed_vars, eff_calc, cached_e = surf_mod._relax_variant_batch(
        [v0, v1],
        calculator=shared_calc,
        mode="ionic_only",
        optimizer_name="fire",
        fmax=0.05,
        steps=1,
        config=AdsorptionConfig(),
        context="test_alias",
        material_type="slab",
    )
    assert cached_e == pytest.approx([-5.0, -1.0])
    assert all(rv.calc is None for rv in relaxed_vars)
    best_e, best_atoms, err = surf_mod._rank_alloy_variants(
        relaxed_vars,
        calculator=eff_calc,
        precomputed_energies=cached_e,
        material_type="slab",
    )
    assert err is None and best_atoms is not None
    assert best_e == pytest.approx(-5.0)
    assert best_atoms.calc is None

    # 2. Direct Branch 1 call with aliased calculator on best_idx=0 also detaches stale calc.
    aliased_0, aliased_1 = v0.copy(), v1.copy()
    aliased_0.calc = shared_calc
    aliased_1.calc = shared_calc
    _, best_direct, _ = surf_mod._rank_alloy_variants(
        [aliased_0, aliased_1],
        calculator=shared_calc,
        precomputed_energies=[-5.0, -1.0],
        material_type="slab",
    )
    assert best_direct is not None and best_direct.calc is None

    # 3. Branch 2 must not blindly pick index 0 when variants alias one calculator.
    branch2_calc = _z_energy_calc(-1.0, -8.0)
    branch2_calc.results = {"energy": -1.0}
    b0, b1 = v0.copy(), v1.copy()
    b0.calc = branch2_calc
    b1.calc = branch2_calc
    best_e2, best_at2, err2 = surf_mod._rank_alloy_variants(
        [b0, b1],
        calculator=branch2_calc,
        material_type="slab",
    )
    assert err2 is None and best_at2 is not None
    assert best_e2 == pytest.approx(-8.0)
    assert float(best_at2.positions[0, 2]) == pytest.approx(0.25)

    # 4. _relax_slab_ase_single with TorchSimCalculator snapshots into a fresh precomputed calc.
    ts_model = types.SimpleNamespace(device="cpu", compute_stress=False)
    ts_calc = TorchSimCalculator(
        ts_model, model_name="uma-s-1p1", device="cpu", task_name="oc20"
    )

    def _fake_ts_calculate(self, atoms=None, properties=None, system_changes=None):
        _ = (properties, system_changes)
        n = len(atoms) if atoms is not None else 0
        self.results = {
            "energy": -12.34,
            "free_energy": -12.34,
            "forces": np.zeros((n, 3), dtype=float),
        }

    monkeypatch.setattr(TorchSimCalculator, "calculate", _fake_ts_calculate)
    relaxed_ts = surf_mod._relax_slab_ase_single(
        v0,
        ts_calc,
        mode="ionic_only",
        optimizer_name="fire",
        fmax=0.05,
        steps=1,
        context="ts_ase_fallback",
        material_type="slab",
    )
    assert isinstance(relaxed_ts.calc, TorchSimCalculator)
    assert relaxed_ts.calc is not ts_calc
    assert relaxed_ts.get_potential_energy() == pytest.approx(-12.34)


@pytest.mark.parametrize("symbol", ["H", "O", "N"])
def test_deposit_adatoms_default_separation_prevents_cu111_adjacent_hollow_clashes(
    symbol, tmp_path, caplog
):
    """Default min_adatom_separation for H/O/N exceeds Cu(111) hollow-hollow spacing (~1.47 A)."""
    from metalsurfer._geom_pbc import mic_pairwise_deltas_and_distances

    slab = make_substrate(fcc111("Cu", size=(3, 3, 3), vacuum=8.0))
    n_sub = len(slab.atoms)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.surface_prep._surfaces"):
        caplog.clear()
        res = deposit_adatoms(
            slab,
            symbol,
            coverage_fraction=1.0,
            seed=0,
            relaxation_mode="none",
            results_dir=str(tmp_path / f"adatom_{symbol}"),
            config=AdsorptionConfig(slab_relaxation_mode="none"),
        )
    ad_pos = res.atoms.get_positions()[n_sub:]
    assert len(ad_pos) >= 2
    _, dmat = mic_pairwise_deltas_and_distances(
        ad_pos,
        np.asarray(res.atoms.get_cell(), dtype=float),
        np.asarray(res.atoms.get_pbc(), dtype=bool),
    )
    iu = np.triu_indices_from(dmat, k=1)
    assert float(np.min(dmat[iu])) > 1.5
    assert any(
        r.levelno == logging.WARNING and "min_adatom_separation=" in r.getMessage()
        for r in caplog.records
    )


def test_score_variants_batched_all_nan_serial_salvage_and_single_abort(monkeypatch):
    """All-NaN batch_static falls back to serial on multi-variant and aborts on single variant."""
    from metalsurfer import optimization as opt_mod

    v0 = make_slab(symbol="Cu", nx=2, ny=2, n_layers=1)
    v1 = v0.copy()
    v1.positions[0, 2] += 0.25

    def _make_ts_calc() -> StubCalculator:
        calc = StubCalculator(
            energy_fn=lambda at: (
                float("nan")
                if (float(at.positions[0, 2]) if at is not None else 0.0) < 0.1
                else -7.5
            )
        )
        calc._model = object()  # type: ignore[attr-defined]
        return calc

    monkeypatch.setattr(
        opt_mod,
        "batch_static",
        lambda structures, *_a, **_k: [
            (float("nan"), np.zeros((len(s), 3))) for s in structures
        ],
    )

    # Multi-variant: falls back to serial _consider_variant and salvages v1 (-7.5).
    calc_multi = _make_ts_calc()
    best_e, best_at, err = surf_mod._rank_alloy_variants(
        [v0, v1],
        calculator=calc_multi,
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert err is None and best_at is not None
    assert best_e == pytest.approx(-7.5)
    assert calc_multi.calls == 2

    # Single variant: short-circuits without invoking serial evaluation.
    calc_single = _make_ts_calc()
    best_e1, best_at1, err1 = surf_mod._rank_alloy_variants(
        [v0],
        calculator=calc_single,
        config=AdsorptionConfig(),
        material_type="slab",
    )
    assert best_at1 is None and not np.isfinite(best_e1)
    assert isinstance(err1, ValueError)
    assert calc_single.calls == 0


@pytest.mark.parametrize(
    ("forces_fn", "fmax", "steps", "expected"),
    [
        (None, 0.05, 5, True),
        (lambda at: np.ones((len(at), 3), dtype=float), 0.01, 1, False),
    ],
)
def test_relax_slab_ase_single_stamps_converged_info(forces_fn, fmax, steps, expected):
    """_relax_slab_ase_single sets relaxed.info['converged'] accurately."""
    slab = make_slab(symbol="Cu", nx=2, ny=2, n_layers=1)
    slab.set_constraint()
    relaxed = surf_mod._relax_slab_ase_single(
        slab,
        StubCalculator(energy=-5.0, forces_fn=forces_fn),
        mode="ionic_only",
        optimizer_name="fire",
        fmax=fmax,
        steps=steps,
        context="conv_check",
        material_type="slab",
    )
    assert relaxed.info["converged"] is expected
