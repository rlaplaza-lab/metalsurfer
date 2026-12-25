"""Tests for conformer generation and deduplication."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import (
    create_conformers_from_smiles,
    remove_duplicate_conformers,
)

# ---------------------------------------------------------------------------
# create_conformers_from_smiles
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ethanol_conformers():
    config = AdsorptionConfig(num_conformers=5, seed=42)
    result = create_conformers_from_smiles("CCO", config=config)
    assert result is not None
    return result


def _pairwise_distances(atoms: Atoms) -> np.ndarray:
    pos = atoms.get_positions()
    diffs = pos[:, None, :] - pos[None, :, :]
    return np.linalg.norm(diffs, axis=2)


class TestCreateConformers:
    def test_valid_smiles_returns_conformers_and_energies(self):
        config = AdsorptionConfig(num_conformers=3, seed=42)
        result = create_conformers_from_smiles("O", config=config)
        assert result is not None
        conformers, energies = result
        assert len(conformers) >= 1
        assert len(energies) == len(conformers)
        assert all(np.isfinite(e) for e in energies)
        for c in conformers:
            assert isinstance(c, Atoms)
            assert len(c) == 3  # H2O
            assert sorted(c.get_chemical_symbols()) == ["H", "H", "O"]
            assert np.all(np.isfinite(c.get_positions()))
            # Physical water geometry: O–H ~0.96 Å, H–H ~1.5 Å.
            syms = c.get_chemical_symbols()
            o_idx = syms.index("O")
            h_idxs = [i for i, s in enumerate(syms) if s == "H"]
            pos = c.get_positions()
            oh1 = float(np.linalg.norm(pos[h_idxs[0]] - pos[o_idx]))
            oh2 = float(np.linalg.norm(pos[h_idxs[1]] - pos[o_idx]))
            hh = float(np.linalg.norm(pos[h_idxs[1]] - pos[h_idxs[0]]))
            # Tightened physical water geometry windows.
            assert 0.95 <= oh1 <= 0.98, f"O–H1={oh1:.3f}"
            assert 0.95 <= oh2 <= 0.98, f"O–H2={oh2:.3f}"
            assert 1.20 <= hh <= 1.80, f"H–H={hh:.3f}"
            # H–O–H angle from the bond-vector dot product.
            b1 = pos[h_idxs[0]] - pos[o_idx]
            b2 = pos[h_idxs[1]] - pos[o_idx]
            cosang = float(np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2)))
            angle = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
            assert 102.0 <= angle <= 107.0, f"H–O–H angle={angle:.2f}°"
            # Cell/PBC always set (even without calculator / ts_model).
            assert np.allclose(c.cell.lengths(), [config.vacuum_box_size] * 3)
            assert list(c.get_pbc()) == [False, False, False]

    def test_ethanol_produces_multiple_conformers(self, ethanol_conformers):
        conformers, energies = ethanol_conformers
        assert len(conformers) > 1
        assert all(np.isfinite(e) for e in energies)
        for c in conformers:
            assert len(c) == 9
            assert sorted(c.get_chemical_symbols()) == sorted(
                ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
            )
            dmat = _pairwise_distances(c)
            # No unphysical atomic overlap; C–C / C–O should appear in bond window.
            triu = dmat[np.triu_indices(len(c), k=1)]
            assert float(np.min(triu)) > 0.7, f"atoms too close: {np.min(triu):.3f}"
            # At least one C–C (~1.54 Å) and one C–O (~1.43 Å) contact.
            syms = c.get_chemical_symbols()
            cc = [
                dmat[i, j]
                for i in range(len(c))
                for j in range(i + 1, len(c))
                if syms[i] == "C" and syms[j] == "C"
            ]
            co = [
                dmat[i, j]
                for i in range(len(c))
                for j in range(i + 1, len(c))
                if {syms[i], syms[j]} == {"C", "O"}
            ]
            assert any(1.4 <= d <= 1.7 for d in cc), cc
            assert any(1.2 <= d <= 1.6 for d in co), co

    def test_ethanol_conformer_geometry_windows(self, ethanol_conformers):
        """Tightened C–C / C–O bond and C–C–O angle windows for ethanol."""
        conformers, _energies = ethanol_conformers
        assert conformers
        for c in conformers:
            syms = c.get_chemical_symbols()
            pos = c.get_positions()
            cis = [i for i, s in enumerate(syms) if s == "C"]
            oi = syms.index("O")
            c0, c1 = cis[0], cis[1]
            cc = float(np.linalg.norm(pos[c0] - pos[c1]))
            co = float(np.linalg.norm(pos[c1] - pos[oi]))
            # Tightened physical windows.
            assert 1.50 <= cc <= 1.56, f"C–C={cc:.3f}"
            assert 1.40 <= co <= 1.45, f"C–O={co:.3f}"
            b_c = pos[c0] - pos[c1]
            b_o = pos[oi] - pos[c1]
            cosang = float(
                np.dot(b_c, b_o) / (np.linalg.norm(b_c) * np.linalg.norm(b_o))
            )
            cco = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
            assert 107.0 <= cco <= 112.0, f"C–C–O angle={cco:.2f}°"
        # Trans/gauche rotamer energy ordering is intentionally NOT asserted:
        # create_conformers_from_smiles returns constant (zero) energies here,
        # not a real force-field ranking, so any ordering would be meaningless.

    def test_invalid_smiles_returns_none(self):
        config = AdsorptionConfig(num_conformers=3, seed=42)
        result = create_conformers_from_smiles("not_valid!!!", config=config)
        assert result is None

    def test_different_seed_may_differ(self):
        """Different seeds can produce different conformers for flexible molecules."""
        cfg1 = AdsorptionConfig(num_conformers=10, seed=1)
        cfg2 = AdsorptionConfig(num_conformers=10, seed=999)
        r1 = create_conformers_from_smiles("CCCC", config=cfg1)
        r2 = create_conformers_from_smiles("CCCC", config=cfg2)
        assert r1 is not None and r2 is not None
        c1, e1 = r1
        c2, e2 = r2
        assert len(c1) >= 1 and len(c2) >= 1
        assert len(e1) == len(c1) and len(e2) == len(c2)
        # For butane (CCCC), different seeds typically yield different conformers
        pos1 = frozenset(tuple(c.get_positions().flatten().round(6)) for c in c1)
        pos2 = frozenset(tuple(c.get_positions().flatten().round(6)) for c in c2)
        assert pos1 != pos2, (
            "Different seeds (1 vs 999) should produce different conformer sets for CCCC"
        )

    def test_single_atom_smiles(self):
        config = AdsorptionConfig(num_conformers=3, seed=42)
        result = create_conformers_from_smiles("[He]", config=config)
        assert result is not None
        conformers, _ = result
        assert len(conformers) == 1
        assert len(conformers[0]) == 1

    def test_deduplication_is_applied(self):
        """Water is rigid; 20 conformers should deduplicate to far fewer."""
        config = AdsorptionConfig(
            num_conformers=20,
            seed=42,
            rmsd_dedup_threshold=0.5,
            energy_dedup_threshold=1.0,
        )
        result = create_conformers_from_smiles("O", config=config)
        assert result is not None
        conformers, _ = result
        assert len(conformers) == 1, (
            "Water is rigid; deduplication should reduce 20 conformers to one"
        )

    @pytest.mark.parametrize("bad_smiles", ["", "   ", "C.O", "[Na+].[Cl-]"])
    def test_empty_or_multifragment_smiles_returns_none(self, bad_smiles: str):
        """Empty and disconnected multi-fragment SMILES must return None cleanly."""
        config = AdsorptionConfig(num_conformers=3, seed=42)
        assert create_conformers_from_smiles(bad_smiles, config=config) is None

    def test_large_64bit_seed_does_not_overflow_rdkit(self):
        """64-bit seeds must fold cleanly into RDKit's 32-bit signed int range."""
        config = AdsorptionConfig(num_conformers=4, seed=2**40)
        result = create_conformers_from_smiles("CCO", config=config)
        assert result is not None
        conformers, energies = result
        assert len(conformers) >= 1
        assert len(conformers) == len(energies)

    @pytest.mark.parametrize(
        ("smiles", "expected_charge", "expected_spin"),
        [
            ("O", 0, 1),
            ("[NH4+]", 1, 1),
            ("[OH-]", -1, 1),
            ("[CH3]", 0, 2),
            ("[O][O]", 0, 3),
        ],
    )
    def test_charge_and_spin_populated_in_atoms_info(
        self,
        smiles: str,
        expected_charge: int,
        expected_spin: int,
    ):
        """Generated conformers carry formal charge and spin multiplicity in atoms.info."""
        config = AdsorptionConfig(num_conformers=2, seed=42)
        result = create_conformers_from_smiles(smiles, config=config)
        assert result is not None
        conformers, _ = result
        assert len(conformers) >= 1
        for atoms in conformers:
            assert atoms.info["charge"] == expected_charge
            assert atoms.info["spin"] == expected_spin

    @pytest.mark.parametrize(
        ("smiles", "expected_count"),
        [
            ("C", 1),
            ("CC", 1),
            ("CCO", 3),
        ],
    )
    def test_symmetry_aware_conformer_dedup(self, smiles: str, expected_count: int):
        """Automorphic conformers (CH4, staggered C2H6) collapse via GetBestRMS."""
        config = AdsorptionConfig(num_conformers=20, seed=42)
        result = create_conformers_from_smiles(smiles, config=config)
        assert result is not None
        conformers, energies = result
        assert len(conformers) == expected_count
        assert len(energies) == expected_count

    def test_calculator_scoring_detaches_calc_and_scores_conformers(self):
        """Passing an ASE calculator evaluates energy and detaches atoms.calc afterwards."""
        from ase.calculators.emt import EMT

        config = AdsorptionConfig(num_conformers=2, seed=42)
        result = create_conformers_from_smiles("O", calculator=EMT(), config=config)
        assert result is not None
        conformers, energies = result
        assert len(conformers) == 1
        assert conformers[0].calc is None
        assert np.isfinite(energies[0]) and energies[0] != 0.0


# ---------------------------------------------------------------------------
# remove_duplicate_conformers
# ---------------------------------------------------------------------------


class TestRemoveDuplicateConformers:
    def _make_conformer(self, offset: float = 0.0, energy: float = 0.0):
        return Atoms(
            "OH2",
            positions=[
                [0.0 + offset, 0.0, 0.0],
                [0.96 + offset, 0.0, 0.24],
                [-0.24 + offset, 0.93, 0.24],
            ],
        ), energy

    def test_single_conformer_unchanged(self):
        c, e = self._make_conformer()
        result_c, result_e = remove_duplicate_conformers([c], [e])
        assert len(result_c) == 1
        assert result_e == [e]
        np.testing.assert_allclose(result_c[0].positions, c.positions)

    def test_empty_list_unchanged(self):
        result_c, result_e = remove_duplicate_conformers([], [])
        assert result_c == []
        assert result_e == []

    def test_identical_conformers_deduplicated(self):
        c1, e1 = self._make_conformer(0.0, 0.0)
        c2, e2 = self._make_conformer(0.0, 0.0)
        result_c, _ = remove_duplicate_conformers(
            [c1, c2], [e1, e2], distance_threshold=0.5, energy_threshold=0.1
        )
        assert len(result_c) == 1

    def test_different_geometry_kept(self):
        """Two non-equivalent conformers must both survive dedup (QC #4)."""
        c1 = Atoms(
            "OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.24], [-0.24, 0.93, 0.24]]
        )
        # Stretched water: clearly different O-H / H-H distances from c1.
        c2 = Atoms(
            "OH2", positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-1.8, 0.0, 0.0]]
        )
        result_c, _ = remove_duplicate_conformers(
            [c1, c2], [0.0, 0.0], distance_threshold=0.5, energy_threshold=0.1
        )
        assert len(result_c) == 2

    def test_different_energies_kept(self):
        c1, e1 = self._make_conformer(0.0, 0.0)
        c2, e2 = self._make_conformer(0.0, 5.0)
        result_c, _ = remove_duplicate_conformers(
            [c1, c2], [e1, e2], distance_threshold=0.5, energy_threshold=0.1
        )
        assert len(result_c) == 2

    def test_threshold_boundary(self):
        c1, e1 = self._make_conformer(0.0, 0.0)
        c2, e2 = self._make_conformer(0.0, 0.04)
        c3, e3 = self._make_conformer(0.0, 0.06)
        result_c, result_e = remove_duplicate_conformers(
            [c1, c2], [e1, e2], distance_threshold=10.0, energy_threshold=0.05
        )
        assert len(result_c) == 1
        assert result_e == [0.0]
        result_c2, result_e2 = remove_duplicate_conformers(
            [c1, c3], [e1, e3], distance_threshold=10.0, energy_threshold=0.05
        )
        assert len(result_c2) == 2
        assert result_e2 == [0.0, 0.06]

    def test_sorted_by_energy(self):
        c1, e1 = self._make_conformer(0.0, 2.0)
        c2, e2 = self._make_conformer(5.0, 1.0)
        c3, e3 = self._make_conformer(10.0, 3.0)
        result_c, result_e = remove_duplicate_conformers(
            [c1, c2, c3], [e1, e2, e3], distance_threshold=0.5, energy_threshold=0.01
        )
        assert result_e == [1.0, 2.0, 3.0]
        assert [float(c.positions[0, 0]) for c in result_c] == [5.0, 0.0, 10.0]

    def test_rotated_identical_conformer_deduplicated(self):
        """A rotated copy is orientation-equivalent and must be removed (QC #4)."""
        c1, e1 = self._make_conformer(0.0, 0.0)
        pos = c1.get_positions()
        # Rotate 90 degrees about the x-axis.
        rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        c2 = c1.copy()
        c2.set_positions(pos @ rot.T)
        # Sanity: the raw COM-centred Euclidean RMSD is large (pre-fix bug).
        pc = pos - pos.mean(axis=0)
        qc = c2.get_positions() - c2.get_positions().mean(axis=0)
        raw_rmsd = float(np.sqrt(np.mean(np.sum((pc - qc) ** 2, axis=1))))
        assert raw_rmsd > 0.5
        result_c, _ = remove_duplicate_conformers(
            [c1, c2], [e1, 0.0], distance_threshold=0.5, energy_threshold=0.1
        )
        assert len(result_c) == 1

    def test_length_mismatch_raises_value_error(self):
        c1, _ = self._make_conformer()
        with pytest.raises(ValueError, match="same length"):
            remove_duplicate_conformers([c1], [0.0, 1.0])

    def test_non_finite_energies_and_mismatched_symbols_handled(self):
        c1, _ = self._make_conformer(0.0, 0.0)
        c_nan, _ = self._make_conformer(0.0, float("nan"))
        c_nh3 = Atoms(
            "NH2",
            positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.24], [-0.24, 0.93, 0.24]],
        )
        c_ch4 = Atoms(
            "CH4",
            positions=[
                [0.0, 0.0, 0.0],
                [0.63, 0.63, 0.63],
                [-0.63, -0.63, 0.63],
                [-0.63, 0.63, -0.63],
                [0.63, -0.63, -0.63],
            ],
        )
        kept_c, kept_e = remove_duplicate_conformers(
            [c_nan, c1, c_nh3, c_ch4],
            [float("nan"), 0.0, 0.0, 0.0],
            distance_threshold=0.5,
            energy_threshold=0.1,
        )
        assert len(kept_c) == 3
        assert kept_e == [0.0, 0.0, 0.0]
        assert remove_duplicate_conformers([c_nan], [float("inf")]) == ([], [])


def test_create_conformers_preserves_mapped_h_and_detaches_ase_calc():
    """Atom-mapped explicit Hs preserve index alignment and ASE calc is detached after scoring."""
    from ase.calculators.emt import EMT

    cfg = AdsorptionConfig(num_conformers=2, seed=7)
    res = create_conformers_from_smiles("[H:1][O][H]", calculator=EMT(), config=cfg)
    assert res is not None
    conformers, energies = res
    assert len(conformers) >= 1
    assert len(energies) == len(conformers)
    # Mapped [H:1] stays at atom index 0 (ahead of O at index 1).
    assert conformers[0].get_chemical_symbols()[0] == "H"
    assert conformers[0].get_chemical_symbols()[1] == "O"
    assert all(c.calc is None for c in conformers)


def test_create_conformers_embed_retry_uff_fallback_and_nonfinite_filter(monkeypatch):
    """Cover random-coords retry, MMFF->UFF fallback, UFF error, and NaN coord filtering."""
    from rdkit.Chem import AllChem

    cfg = AdsorptionConfig(num_conformers=2, seed=11)
    orig_embed = AllChem.EmbedMultipleConfs

    # 1. Both embed attempts empty -> None.
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *_a, **_k: [])
    assert create_conformers_from_smiles("O", config=cfg) is None

    # 2. First embed empty, useRandomCoords=True retry succeeds; MMFF unavailable -> UFF fails -> raw finite kept.
    embed_calls: list[bool] = []

    def _retry_embed(mol, **kwargs):
        use_rand = bool(kwargs.get("useRandomCoords", False))
        embed_calls.append(use_rand)
        if not use_rand:
            return []
        return orig_embed(mol, **kwargs)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", _retry_embed)
    monkeypatch.setattr(AllChem, "MMFFGetMoleculeProperties", lambda _m: None)

    def _uff_boom(*_a, **_k):
        raise RuntimeError("UFF unavailable")

    monkeypatch.setattr(AllChem, "UFFOptimizeMoleculeConfs", _uff_boom)
    res = create_conformers_from_smiles("CCO", config=cfg)
    assert res is not None
    assert embed_calls == [False, True]
    assert len(res[0]) >= 1 and len(res[1]) == len(res[0])

    # 3. All conformers non-finite -> returns None.
    class _NanConf:
        def GetPositions(self):
            return np.full((3, 3), np.nan)

    class _NanMol:
        def GetConformer(self, _cid):
            return _NanConf()

    from rdkit import Chem

    monkeypatch.setattr(Chem, "AddHs", lambda _m: _NanMol())
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *_a, **_k: [0])
    assert create_conformers_from_smiles("O", config=cfg) is None
