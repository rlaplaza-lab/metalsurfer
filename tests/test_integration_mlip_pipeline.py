"""Integration tests: real MLIP pipeline via process_molecule."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import hcp0001
from ase.cluster import Icosahedron
from ase.io import read

from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import ReferenceEnergies, ScreeningResult
from metalsurfer.placement._constants import (
    _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM,
)
from metalsurfer.surface_prep import apply_surface_constraints, prepare_substrate
from metalsurfer.workflow import calculate_reference_energies, process_molecule
from tests.conftest import (
    E_ADS_MLIP_TOL,
    GPU_AUTOBATCH,
    adsorbate_symbol_pair_distance,
    assert_energy_identity,
    pair_distance,
)
from tests.mlip_marks import GPU_MLIP_MARKS, load_uma

pytestmark = GPU_MLIP_MARKS

_MLIP_CASE_IDS = (
    pytest.param("ethene_ru", marks=pytest.mark.gpu_smoke),
    "h2_ru",
    "h2_pt13",
    "co2_mof",
)


def _pt13_icosahedron():
    """ASE Pt₁₃ icosahedron in a non-periodic cell (matches the H₂ NP example)."""
    atoms = Icosahedron("Pt", noshells=2)
    atoms.set_cell([30.0, 30.0, 30.0])
    atoms.center()
    atoms.pbc = False
    return atoms


def _local_ru_001_slab() -> Atoms:
    """Local Ru(0001) slab via ASE hcp0001 (fcc111 needs an explicit a for Ru)."""
    return apply_surface_constraints(
        hcp0001("Ru", size=(4, 4, 3), vacuum=10.0), material_type="slab"
    )


def _run_mlip_pipeline(
    case_id: str,
) -> tuple[list[ScreeningResult], int, ReferenceEnergies, str]:
    if case_id == "ethene_ru":
        num_placements = 12
        config = AdsorptionConfig(
            seed=42,
            num_conformers=3,
            num_placements=num_placements,
            device="cuda",
            min_pbc_image_separation=4.5,
            slab_relaxation_mode="none",
            **GPU_AUTOBATCH,
        )
        assert config.skip_topology_check is False
        assert config.skip_desorption_check is False
        slab = prepare_substrate(
            slab=_local_ru_001_slab(),
            config=config,
            results_dir="results_test_ethene",
            material_type="slab",
        )
        smiles, name, surface_type = "C=C", "ethene", "Ru_001"
    elif case_id == "h2_ru":
        num_placements = 10
        config = AdsorptionConfig(
            seed=42,
            num_conformers=1,
            num_placements=num_placements,
            device="cuda",
            enable_dissociative_placement=True,
            skip_topology_check=True,
            min_pbc_image_separation=4.5,
            slab_relaxation_mode="none",
            **GPU_AUTOBATCH,
        )
        assert config.skip_desorption_check is False
        slab = prepare_substrate(
            slab=_local_ru_001_slab(),
            config=config,
            results_dir="results_test_h2_ru_slab",
            material_type="slab",
        )
        smiles, name, surface_type = "[H][H]", "H2", "h2_ru_slab"
    elif case_id == "h2_pt13":
        num_placements = 5
        config = AdsorptionConfig(
            seed=42,
            num_conformers=1,
            num_placements=num_placements,
            device="cuda",
            slab_relaxation_mode="ionic_only",
            enable_dissociative_placement=True,
            skip_topology_check=True,
            **GPU_AUTOBATCH,
        )
        slab = prepare_substrate(
            slab=_pt13_icosahedron(),
            config=config,
            results_dir="results_test_h2_pt13",
            material_type="nanoparticle",
        )
        smiles, name, surface_type = "[H][H]", "H2", "h2_pt13"
    elif case_id == "co2_mof":
        num_placements = 5
        config = AdsorptionConfig(
            slab_relaxation_mode="none",
            seed=42,
            num_conformers=1,
            num_placements=num_placements,
            device="cuda",
            # MOF pores: UMA often leaves residual forces ~0.06–0.1 eV/Å after
            # the default stage budget; allow that window for this e2e gate.
            max_force_convergence=0.15,
            relaxation_steps=325,
            **GPU_AUTOBATCH,
        )
        assert config.skip_topology_check is False
        assert config.skip_desorption_check is False
        cif_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "examples",
            "mof_structures",
            "RUBTAK01.cif",
        )
        slab = prepare_substrate(
            slab=read(cif_path),
            config=config,
            results_dir="results_test_co2_mof",
            align=False,
            material_type="porous",
        )
        smiles, name, surface_type = "O=C=O", "CO2", "co2_mof"
    else:
        raise ValueError(f"unknown case_id: {case_id}")

    if case_id != "co2_mof":
        assert config.relaxation_steps == 200

    calculator, ts_model = load_uma(config.model_name, config.device, config.task_name)
    ref = calculate_reference_energies(
        slab, calculator, [name], [smiles], ts_model=ts_model, config=config
    )
    results = process_molecule(
        smiles,
        name,
        slab,
        calculator,
        ref,
        ts_model=ts_model,
        config=config,
        surface_type=surface_type,
    ).results
    return results, num_placements, ref, name


def _assert_ethene_ru(
    results: list[ScreeningResult],
    num_placements: int,
    *,
    expected_slab: float,
    expected_adsorbate: float,
) -> None:
    min_ok = max(6, int(math.ceil(0.5 * num_placements)))
    assert len(results) >= min_ok, (
        f"Expected >= {min_ok}/{num_placements} valid placements, got {len(results)}"
    )

    e_ads = np.array([r.energy_adsorption for r in results])
    # QC (uma-s-1p2 + oc25, ASE Ru slab, unrelaxed): best ≈ −0.14 eV.
    # A contact near 0.2 eV and a van der Waals start near 0.6 eV at ~3 Å
    # both occur; close contacts stay under 0.30 eV.
    assert float(e_ads.min()) < -0.10, (
        f"Best E_ads regression lock (< -0.10 eV) failed for ethene on Ru, "
        f"got min {e_ads.min():.3f}; all: {e_ads}"
    )
    n_exothermic = int(np.sum(e_ads < 0.0))
    assert n_exothermic >= max(3, len(e_ads) // 3), (
        f"At least a third of ethene/Ru placements should be exothermic, "
        f"got {n_exothermic}/{len(e_ads)}; all: {e_ads}"
    )
    for result in results:
        if float(result.distance) < 2.8:
            assert result.energy_adsorption < 0.30, (
                f"Chemisorbed ethene/Ru E_ads should stay below 0.30 eV, "
                f"got {result.energy_adsorption:.3f} at {result.distance:.2f} Å"
            )
        else:
            assert result.energy_adsorption < 1.2, (
                f"Physisorbed ethene/Ru E_ads should stay below 1.2 eV, "
                f"got {result.energy_adsorption:.3f} at {result.distance:.2f} Å"
            )
    assert np.all(e_ads >= -0.30), (
        f"E_ads should be >= -0.30 eV for ethene on Ru, got min {e_ads.min():.3f}"
    )

    spread = float(e_ads.max() - e_ads.min())
    assert spread >= 0.03, (
        f"Expected distribution of E_ads (spread >= 0.03 eV), got spread {spread:.4f}"
    )

    slab_size = len(results[0].atoms) - 6
    for r in results:
        assert_energy_identity(
            r,
            tol=E_ADS_MLIP_TOL,
            expected_slab=expected_slab,
            expected_adsorbate=expected_adsorbate,
        )
        assert 1.5 <= r.distance <= 4.0, (
            f"Adsorbate–surface distance should be 1.5–4 Å, got {r.distance:.2f}"
        )
        ads = r.atoms[r.slab_size :]
        assert len(ads) == 6
        assert sorted(ads.get_chemical_symbols()) == ["C", "C", "H", "H", "H", "H"]
        assert r.placement_descriptor is not None
        assert r.placement_descriptor.surface_ref_z_abs is not None
        cc = adsorbate_symbol_pair_distance(r.atoms, slab_size, "C")
        assert 1.30 <= cc <= 1.50, (  # UMA on Ru(0001): ~1.455 Å; allow float noise
            f"C=C bond length should be ~1.34–1.46 Å (1.30–1.50), got {cc:.3f}"
        )


def _assert_h2_ru(
    results: list[ScreeningResult],
    num_placements: int,
    *,
    expected_slab: float,
    expected_adsorbate: float,
) -> None:
    min_ok = max(5, int(math.ceil(0.5 * num_placements)))
    assert len(results) >= min_ok, (
        f"Expected >= {min_ok}/{num_placements} valid placements, got {len(results)}"
    )

    e_ads = np.array([r.energy_adsorption for r in results])
    # QC (uma-s-1p2 + oc25, frozen Ru slab): dissociated basin ≈ −0.36 to
    # −0.43 eV near 1.87 Å. A van der Waals start can stay molecular near
    # 3.1 Å and about +0.60 eV. Best-lock requires the dissociated basin.
    assert np.all(np.isfinite(e_ads))
    assert float(e_ads.min()) < -0.30, (
        f"Best E_ads regression lock (< -0.30 eV) failed for H2 on Ru, got {e_ads}"
    )
    for result in results:
        if float(result.distance) < 2.5:
            assert result.energy_adsorption < 0.05, (
                f"Close H2/Ru E_ads should stay below 0.05 eV, "
                f"got {result.energy_adsorption:.3f} at {result.distance:.2f} Å"
            )
        else:
            assert result.energy_adsorption < 1.2, (
                f"Standoff H2/Ru E_ads should stay below 1.2 eV, "
                f"got {result.energy_adsorption:.3f} at {result.distance:.2f} Å"
            )
    assert np.all(e_ads >= -0.55), (
        f"E_ads should be >= -0.55 eV for H2 on Ru, got min {e_ads.min():.3f}"
    )

    site_ids = set()
    for r in results:
        assert_energy_identity(
            r,
            tol=E_ADS_MLIP_TOL,
            expected_slab=expected_slab,
            expected_adsorbate=expected_adsorbate,
        )
        assert r.placement_descriptor.orientation_type == "dissociative"
        assert r.placement_descriptor.site_source == "dissociative_hollow_pair"
        assert 1.5 <= r.distance <= 4.0, (
            f"Adsorbate–surface distance should be 1.5–4 Å, got {r.distance:.2f}"
        )
        if r.placement_descriptor.site_index is not None:
            site_ids.add(int(r.placement_descriptor.site_index))

    assert len(results) >= 2, (
        f"Expected multi-site coverage, got {len(results)} results"
    )
    assert len(site_ids) >= 2, f"Expected multi-site coverage, got {site_ids}"

    slab_size = len(results[0].atoms) - 2
    hh_lengths = [
        adsorbate_symbol_pair_distance(r.atoms, slab_size, "H") for r in results
    ]
    for hh in hh_lengths:
        # Molecular H2 or dissociated up to production adjacent-sep cap.
        assert (0.7 <= hh <= 0.9) or (
            1.5 <= hh <= _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM
        ), f"H–H should be molecular or dissociated, got {hh:.3f} (all={hh_lengths})"


def _assert_h2_pt13(
    results: list[ScreeningResult],
    num_placements: int,
    *,
    expected_slab: float,
    expected_adsorbate: float,
) -> None:
    # Dissociative pairing on an icosahedron is highly symmetric: several
    # initial hollow/bridge pairs often relax to a small set of unique
    # chemisorbed poses after RMSD dedup. Require at least one survivor with
    # the physics band.
    assert len(results) >= 1, (
        f"Expected >= 1/{num_placements} unique placements after hollow-pair "
        f"screening, got {len(results)}"
    )

    e_ads = np.array([r.energy_adsorption for r in results])
    # QC (uma-s-1p2 + oc25, prep-relaxed Pt₁₃ ico): ≈ −1.52 eV at 1.71 Å
    # (tighter hollow) and ≈ −1.13 eV at 1.78 Å. Best-lock requires −1.52 basin.
    assert np.all(np.isfinite(e_ads))
    assert float(e_ads.min()) < -1.40, (
        f"Best E_ads regression lock (< -1.40 eV) failed for H2 on Pt13, got {e_ads}"
    )
    assert np.all(e_ads < 0.0), (
        f"E_ads should stay favorable (< 0 eV) for H2 on Pt13, got {e_ads}"
    )
    assert np.all(e_ads >= -1.60), (
        f"E_ads should be >= -1.60 eV for H2 on Pt13, got min {e_ads.min():.3f}"
    )

    slab_size = len(results[0].atoms) - 2
    for r in results:
        assert_energy_identity(
            r,
            tol=E_ADS_MLIP_TOL,
            expected_slab=expected_slab,
            expected_adsorbate=expected_adsorbate,
        )
        assert r.placement_descriptor is not None
        assert r.placement_descriptor.orientation_type == "dissociative"
        assert r.placement_descriptor.site_type in ("hollow", "bridge")
        assert 1.5 <= r.distance <= 2.2, (
            f"Adsorbate–surface distance should be chemisorption (1.5–2.2 Å), "
            f"got {r.distance:.2f}"
        )
        hh = adsorbate_symbol_pair_distance(r.atoms, slab_size, "H")
        assert 1.5 <= hh <= _DISSOCIATIVE_MAX_ADJACENT_SEP_CAP_ANGSTROM, (
            f"H–H should stay dissociated on Pt13, got {hh:.3f}"
        )


def _co_bond_lengths(atoms, slab_size: int) -> tuple[float, float]:
    ads = atoms[slab_size:]
    syms = ads.get_chemical_symbols()
    c_indices = [i for i, s in enumerate(syms) if s == "C"]
    o_indices = [i for i, s in enumerate(syms) if s == "O"]
    if len(c_indices) != 1 or len(o_indices) != 2:
        return float("nan"), float("nan")
    pos = ads.get_positions()
    cell = atoms.get_cell()
    return (
        pair_distance(pos[c_indices[0]], pos[o_indices[0]], cell=cell),
        pair_distance(pos[c_indices[0]], pos[o_indices[1]], cell=cell),
    )


def _assert_co2_mof(
    results: list[ScreeningResult],
    num_placements: int,
    *,
    expected_slab: float,
    expected_adsorbate: float,
) -> None:
    # Allow at most one same-cage collapse after relaxation and dedup.
    min_ok = max(4, num_placements - 1)
    assert len(results) >= min_ok, (
        f"Expected >= {min_ok}/{num_placements} unique placements, got {len(results)}"
    )

    e_ads = np.array([r.energy_adsorption for r in results])
    # QC (uma-s-1p2 + oc25): physisorbed CO2. The five starts relax to distinct
    # pore/wall minima in about [-0.30, -0.27] eV near 2.5-3.3 A (reference
    # minimum ~-0.301 eV). Uniqueness is enforced above and by distinct sites
    # below, so the spread floor only guards against numerical collapse.
    assert np.all(e_ads < 0.05), (
        f"E_ads should stay in a physisorption window (< 0.05 eV), got {e_ads}"
    )
    assert np.all(e_ads >= -0.35), (
        f"E_ads should be >= -0.35 eV for CO2 in MOF, got min {e_ads.min():.3f}"
    )
    assert float(e_ads.min()) < -0.27, (
        f"Best E_ads regression lock (< -0.27 eV) failed for CO2 in MOF, got {e_ads}"
    )

    spread = float(e_ads.max() - e_ads.min())
    assert spread >= 0.01, (
        f"Expected distribution of E_ads (spread >= 0.01 eV), got spread {spread:.4f}"
    )

    site_ids = set()
    slab_size = len(results[0].atoms) - 3
    for r in results:
        assert_energy_identity(
            r,
            tol=E_ADS_MLIP_TOL,
            expected_slab=expected_slab,
            expected_adsorbate=expected_adsorbate,
        )
        assert 1.5 <= r.distance <= 4.0, (
            f"Adsorbate–surface distance should be 1.5–4.0 Å, got {r.distance:.2f}"
        )
        assert r.placement_descriptor is not None
        assert r.placement_descriptor.surface_ref_z_abs is not None
        assert r.placement_descriptor.site_index is not None
        site_ids.add(int(r.placement_descriptor.site_index))
        co1, co2 = _co_bond_lengths(r.atoms, slab_size)
        assert 1.08 <= co1 <= 1.30, (
            f"C–O bond length should be ~1.16 Å (1.08–1.30), got {co1:.3f}"
        )
        assert 1.08 <= co2 <= 1.30, (
            f"C–O bond length should be ~1.16 Å (1.08–1.30), got {co2:.3f}"
        )
        ads = r.atoms[slab_size:]
        syms = ads.get_chemical_symbols()
        assert sorted(syms) == ["C", "O", "O"]
        c_idx = syms.index("C")
        o_idxs = [i for i, s in enumerate(syms) if s == "O"]
        pos = ads.get_positions()
        cell = np.asarray(r.atoms.get_cell(), dtype=float)
        v1 = pos[o_idxs[0]] - pos[c_idx]
        v2 = pos[o_idxs[1]] - pos[c_idx]
        v1 = v1 - np.round(v1 @ np.linalg.inv(cell)) @ cell
        v2 = v2 - np.round(v2 @ np.linalg.inv(cell)) @ cell
        cosang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        angle = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
        assert 172.0 <= angle <= 180.0, (
            f"O–C–O angle should be ~180° (172–180), got {angle:.1f}"
        )
    assert len(site_ids) == len(results), (
        f"Expected one distinct site per structure, got {sorted(site_ids)}"
    )


@pytest.mark.parametrize("case_id", _MLIP_CASE_IDS)
def test_mlip_pipeline(case_id: str, workdir) -> None:
    # workdir chdirs into a temp dir so results_test_* do not land in the repo root.
    results, num_placements, ref, name = _run_mlip_pipeline(case_id)
    ref_kw = {
        "expected_slab": ref.slab_energy,
        "expected_adsorbate": ref.molecule_energies[name],
    }
    match case_id:
        case "ethene_ru":
            _assert_ethene_ru(results, num_placements, **ref_kw)
        case "h2_ru":
            _assert_h2_ru(results, num_placements, **ref_kw)
        case "h2_pt13":
            _assert_h2_pt13(results, num_placements, **ref_kw)
        case "co2_mof":
            _assert_co2_mof(results, num_placements, **ref_kw)
        case _:
            raise AssertionError(f"unknown case_id: {case_id}")
