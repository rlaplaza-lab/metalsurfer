"""Tests for conformer generation and deduplication."""

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import (
    create_conformers_from_smiles,
    remove_duplicate_conformers,
)
from tests.conftest import make_water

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
            ("O=O", 0, 3),
            ("S=S", 0, 3),
            ("[He]", 0, 1),
            ("[H]", 0, 2),
            ("[B]", 0, 2),
            ("[C]", 0, 3),
            ("[N]", 0, 4),
            ("[O]", 0, 3),
            ("[Si]", 0, 3),
            ("[S]", 0, 3),
            ("[Ti]", 0, 3),
            ("[Cr]", 0, 7),
            ("[Fe]", 0, 5),
            ("[Cu]", 0, 2),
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
        ("smiles", "expected_bounds"),
        [
            ("C", (1, 1)),
            ("CC", (1, 1)),
            ("CCO", (2, 3)),
        ],
    )
    def test_symmetry_aware_conformer_dedup(
        self, smiles: str, expected_bounds: tuple[int, int]
    ):
        """Automorphic conformers (CH4, staggered C2H6) collapse via GetBestRMS."""
        config = AdsorptionConfig(num_conformers=20, seed=42)
        result = create_conformers_from_smiles(smiles, config=config)
        assert result is not None
        conformers, energies = result
        lo, hi = expected_bounds
        assert lo <= len(conformers) <= hi
        assert len(energies) == len(conformers)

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

    def test_polyatomic_open_shell_d_block_warns_spin_fallback(self, caplog):
        """Polyatomic d/f-block species warn when falling back to RDKit radical counts."""
        import logging

        from rdkit import Chem

        from metalsurfer.conformers import _estimate_spin_multiplicity

        mol = Chem.AddHs(Chem.MolFromSmiles("[Fe]=O"))
        with caplog.at_level(logging.WARNING, logger="metalsurfer.conformers"):
            spin = _estimate_spin_multiplicity(mol)
        assert spin == 1
        assert any("d/f-block element(s) Fe" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# remove_duplicate_conformers
# ---------------------------------------------------------------------------


class TestRemoveDuplicateConformers:
    def _make_conformer(self, offset: float = 0.0, energy: float = 0.0):
        water = make_water()
        if offset:
            water.translate([offset, 0.0, 0.0])
        return water, energy

    @pytest.mark.parametrize(
        ("case", "dist_thresh", "e_thresh", "expected_energies"),
        [
            ("empty", 0.5, 0.1, []),
            ("single", 0.5, 0.1, [0.0]),
            ("identical", 0.5, 0.1, [0.0]),
            ("different_geometry", 0.5, 0.1, [0.0, 0.0]),
            ("different_energies", 0.5, 0.1, [0.0, 5.0]),
            ("threshold_below", 10.0, 0.05, [0.0]),
            ("threshold_above", 10.0, 0.05, [0.0, 0.06]),
            ("rotated_identical", 0.5, 0.1, [0.0]),
        ],
    )
    def test_core_dedup_cases(self, case, dist_thresh, e_thresh, expected_energies):
        c1, _ = self._make_conformer(0.0, 0.0)
        if case == "empty":
            confs, energies = [], []
        elif case == "single":
            confs, energies = [c1], [0.0]
        elif case == "identical":
            confs, energies = [c1, c1.copy()], [0.0, 0.0]
        elif case == "different_geometry":
            c2 = Atoms("OH2", positions=[[0, 0, 0], [1.8, 0, 0], [-1.8, 0, 0]])
            confs, energies = [c1, c2], [0.0, 0.0]
        elif case == "different_energies":
            confs, energies = [c1, c1.copy()], [0.0, 5.0]
        elif case == "threshold_below":
            confs, energies = [c1, c1.copy()], [0.0, 0.04]
        elif case == "threshold_above":
            confs, energies = [c1, c1.copy()], [0.0, 0.06]
        else:  # rotated_identical: 90° rotation has large raw RMSD but collapses via Kabsch
            pos = c1.get_positions()
            rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
            c2 = c1.copy()
            c2.set_positions(pos @ rot.T)
            pc = pos - pos.mean(axis=0)
            qc = c2.get_positions() - c2.get_positions().mean(axis=0)
            assert float(np.sqrt(np.mean(np.sum((pc - qc) ** 2, axis=1)))) > 0.5
            confs, energies = [c1, c2], [0.0, 0.0]

        kept_c, kept_e = remove_duplicate_conformers(
            confs,
            energies,
            distance_threshold=dist_thresh,
            energy_threshold=e_thresh,
        )
        assert kept_e == expected_energies
        assert len(kept_c) == len(expected_energies)
        if case == "single":
            np.testing.assert_allclose(kept_c[0].positions, c1.positions)

    def test_sorted_by_energy(self):
        c1, e1 = self._make_conformer(0.0, 2.0)
        c2, e2 = self._make_conformer(5.0, 1.0)
        c3, e3 = self._make_conformer(10.0, 3.0)
        result_c, result_e = remove_duplicate_conformers(
            [c1, c2, c3], [e1, e2, e3], distance_threshold=0.5, energy_threshold=0.01
        )
        assert result_e == [1.0, 2.0, 3.0]
        assert [float(c.positions[0, 0]) for c in result_c] == [5.0, 0.0, 10.0]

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
        def GetNumAtoms(self):
            return 3

        def GetConformer(self, _cid):
            return _NanConf()

    from rdkit import Chem

    monkeypatch.setattr(Chem, "AddHs", lambda _m: _NanMol())
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *_a, **_k: [0])
    assert create_conformers_from_smiles("O", config=cfg) is None


def test_rdkit_automorphism_fallback_retains_polar_hydrogens():
    """High-symmetry C-H fallback keeps -OH/-NH/-SH hydrogens so polar torsions stay distinct."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    from metalsurfer.conformers import (
        _deduplicate_rdkit_conformers,
        _rdkit_automorphism_maps,
    )

    for smi, hetero_z in (
        ("CC(C)(C)C(C)(C)O", 8),
        ("CC(C)(C)C(C)(C)N", 7),
        ("CC(C)(C)C(C)(C)S", 16),
    ):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        maps = _rdkit_automorphism_maps(mol, Chem)
        assert maps is not None and len(maps) >= 1
        mapped_indices = {pair[0] for pair in maps[0]}
        polar_h = {
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 1
            and atom.GetNeighbors()[0].GetAtomicNum() == hetero_z
        }
        aliphatic_h = {
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 6
        }
        assert polar_h and polar_h <= mapped_indices
        assert aliphatic_h and not (aliphatic_h & mapped_indices)

    # Rotating the -OH dihedral by 180 deg on identical heavy skeleton stays distinct.
    mol_oh = Chem.AddHs(Chem.MolFromSmiles("CC(C)(C)C(C)(C)O"))
    cids = list(AllChem.EmbedMultipleConfs(mol_oh, numConfs=1, randomSeed=42))
    assert len(cids) == 1
    conf0 = mol_oh.GetConformer(cids[0])
    conf1 = Chem.Conformer(conf0)
    o_atom = next(a for a in mol_oh.GetAtoms() if a.GetAtomicNum() == 8)
    h_idx = next(n.GetIdx() for n in o_atom.GetNeighbors() if n.GetAtomicNum() == 1)
    c_idx = next(n.GetIdx() for n in o_atom.GetNeighbors() if n.GetAtomicNum() == 6)
    c2_idx = next(
        n.GetIdx()
        for n in mol_oh.GetAtomWithIdx(c_idx).GetNeighbors()
        if n.GetIdx() != o_atom.GetIdx()
    )
    orig_dih = rdMolTransforms.GetDihedralDeg(
        conf0, c2_idx, c_idx, o_atom.GetIdx(), h_idx
    )
    rdMolTransforms.SetDihedralDeg(
        conf1, c2_idx, c_idx, o_atom.GetIdx(), h_idx, orig_dih + 180.0
    )
    cid1 = mol_oh.AddConformer(conf1, assignId=True)

    syms = [a.GetSymbol() for a in mol_oh.GetAtoms()]
    ase_confs = [
        Atoms(
            symbols=syms, positions=np.asarray(mol_oh.GetConformer(cid).GetPositions())
        )
        for cid in (cids[0], cid1)
    ]
    kept, _ = _deduplicate_rdkit_conformers(
        mol_oh,
        [cids[0], cid1],
        ase_confs,
        [0.0, 0.0],
        Chem=Chem,
        distance_threshold=0.2,
        energy_threshold=1.0,
    )
    assert len(kept) == 2


@pytest.mark.parametrize(
    ("smiles", "expected_spin"),
    [
        ("[La]", 2),
        ("[Ce]", 3),
        ("[Pr]", 4),
        ("[Nd]", 5),
        ("[Pm]", 6),
        ("[Sm]", 7),
        ("[Eu]", 8),
        ("[Gd]", 9),
        ("[Tb]", 6),
        ("[Dy]", 5),
        ("[Ho]", 4),
        ("[Er]", 3),
        ("[Tm]", 2),
        ("[Yb]", 1),
        ("[Lu]", 2),
    ],
)
def test_lanthanide_neutral_atom_spin_multiplicities(smiles: str, expected_spin: int):
    """Neutral lanthanide atoms (Z=57..71) receive ground-state Hund spin multiplicities."""
    config = AdsorptionConfig(num_conformers=1, seed=42)
    result = create_conformers_from_smiles(smiles, config=config)
    assert result is not None
    conformers, _ = result
    assert len(conformers) == 1
    assert conformers[0].info["charge"] == 0
    assert conformers[0].info["spin"] == expected_spin


@pytest.mark.parametrize("ion_smiles", ["[Fe+2]", "[Cu+2]", "[Gd+3]"])
def test_open_shell_block_ion_emits_spin_fallback_warning(ion_smiles: str, caplog):
    """Single d/f-block ions warn when falling back to RDKit radical counts."""
    import logging

    config = AdsorptionConfig(num_conformers=1, seed=42)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.conformers"):
        caplog.clear()
        result = create_conformers_from_smiles(ion_smiles, config=config)
    assert result is not None
    assert any("d/f-block element(s)" in r.message for r in caplog.records)


@pytest.mark.parametrize("smiles", ["[Na+]", "[Cl-]", "[NH4+]", "[Gd]"])
def test_non_df_ions_and_neutral_lanthanides_do_not_warn(smiles: str, caplog):
    """Main-group ions, polyatomic ions, and neutral lanthanides do not emit d/f ion warnings."""
    import logging

    config = AdsorptionConfig(num_conformers=1, seed=42)
    with caplog.at_level(logging.WARNING, logger="metalsurfer.conformers"):
        caplog.clear()
        result = create_conformers_from_smiles(smiles, config=config)
    assert result is not None
    assert not any("d/f-block element(s)" in r.message for r in caplog.records)


def test_single_atom_conformer_dedup_disabled_returns_one():
    """Monoatomic SMILES never emits duplicate conformers when rmsd_dedup_threshold=0."""
    config = AdsorptionConfig(num_conformers=4, rmsd_dedup_threshold=0.0, seed=42)
    result = create_conformers_from_smiles("[He]", config=config)
    assert result is not None
    conformers, _ = result
    assert len(conformers) == 1


def test_create_conformers_warns_on_ff_length_mismatch_and_logs_uff_nonconvergence(
    monkeypatch, caplog
):
    """Mismatched ff_results length warns and falls back; UFF status==1 logs debug (#44)."""
    import logging

    from rdkit.Chem import AllChem

    cfg = AdsorptionConfig(num_conformers=2, seed=7)
    monkeypatch.setattr(AllChem, "MMFFGetMoleculeProperties", lambda _m: None)
    monkeypatch.setattr(
        AllChem, "UFFOptimizeMoleculeConfs", lambda *_a, **_k: [(1, 1.0)]
    )
    with caplog.at_level(logging.WARNING, logger="metalsurfer.conformers"):
        caplog.clear()
        res = create_conformers_from_smiles("CCO", config=cfg)
    assert res is not None and len(res[0]) >= 1
    assert any("returned 1 result(s)" in r.message for r in caplog.records)

    # Matching length with UFF status==1 logs debug non-convergence.
    monkeypatch.setattr(
        AllChem,
        "UFFOptimizeMoleculeConfs",
        lambda mol, **_k: [(1, 0.5)] * mol.GetNumConformers(),
    )
    with caplog.at_level(logging.DEBUG, logger="metalsurfer.conformers"):
        caplog.clear()
        res2 = create_conformers_from_smiles("CCO", config=cfg)
    assert res2 is not None and len(res2[0]) >= 1
    assert any("UFF did not converge" in r.message for r in caplog.records)


def test_radium_single_atom_spin_is_singlet():
    """Alkaline-earth [Ra] (even Z=88) must get spin=1, not doublet spin=2."""
    cfg = AdsorptionConfig(num_conformers=1, seed=0)
    res = create_conformers_from_smiles("[Ra]", config=cfg)
    assert res is not None
    atoms = res[0][0]
    assert atoms.get_chemical_symbols() == ["Ra"]
    assert atoms.info["charge"] == 0
    assert atoms.info["spin"] == 1
