"""Stringent end-to-end coverage across universal substrates and adsorbate classes.

Exercises edge substrates and adsorbate chemistries beyond ideal close-packed
metals: triclinic slabs/frameworks, 2D monolayers (graphene, MoS2), hollow
nanotubes, 1x1 primitive slabs, fcc(110) rectangles, monoatomics (zero
duplicates), heteronuclear linears (CO/NO both poles), multi-binder bidentates
(formate, oxalate, ethylenediamine), dissociative O2/Cl2 on dense FCC(111),
PBC-straddling bulky molecules, and full-placement SO(3) invariance.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from ase import Atoms
from ase.build import fcc100, fcc110, fcc111, graphene, molecule, mx2
from scipy.spatial.transform import Rotation

from metalsurfer._geom_pbc import minimum_image_cartesian_delta
from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.placement.clash import clash_bounds_for_adsorbate
from metalsurfer.placement.cutoffs import tabulated_radii
from metalsurfer.placement.generators import (
    enumerate_placement_specs,
    estimate_placement_spec_capacity,
    generate_placements_from_specs,
)
from metalsurfer.placement.geometry import check_initial_placement_distance
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
    get_symmetry_aware_sites,
    get_unified_sites,
)

from ._helpers import assert_placements_clash_free


def _make_triclinic_slab() -> Atoms:
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    # Apply an oblique triclinic shear to both in-plane and c vectors.
    cell[1] += 0.35 * cell[0]
    cell[2] += np.array([1.4, -0.9, 0.0])
    slab.set_cell(cell, scale_atoms=False)
    slab.set_pbc([True, True, False])
    slab.wrap()
    return slab


def _make_triclinic_porous() -> Atoms:
    # Monoclinic/triclinic Si-O channel framework with non-orthogonal cell angles.
    cell = np.array(
        [
            [11.5, 0.0, 0.0],
            [2.4, 11.2, 0.0],
            [1.6, -1.2, 7.2],
        ],
        dtype=float,
    )
    frac_ring: list[tuple[str, list[float]]] = []
    n_pts = 8
    r = 0.34
    for iz in (0.25, 0.75):
        for k in range(n_pts):
            th = 2.0 * np.pi * k / n_pts
            sym = "Si" if k % 2 == 0 else "O"
            frac_ring.append((sym, [0.5 + r * np.cos(th), 0.5 + r * np.sin(th), iz]))
    return Atoms(
        symbols=[s for s, _ in frac_ring],
        scaled_positions=[f for _, f in frac_ring],
        cell=cell,
        pbc=[True, True, True],
    )


def _make_hollow_nanotube() -> Atoms:
    # Open-ended (8,0)-like carbon nanotube ring stack (finite 0D nanoparticle).
    coords: list[list[float]] = []
    r_tube = 3.6
    for iz in range(4):
        z = iz * 1.42
        phase = (np.pi / 10.0) if iz % 2 else 0.0
        for k in range(10):
            th = 2.0 * np.pi * k / 10.0 + phase
            coords.append([r_tube * np.cos(th), r_tube * np.sin(th), z])
    atoms = Atoms("C" * len(coords), positions=coords, pbc=False)
    atoms.center(vacuum=8.0)
    return atoms


def test_triclinic_slab_and_porous_sites_and_placement() -> None:
    """Skewed triclinic slabs and porous frameworks enumerate valid sites and placements."""
    cfg = AdsorptionConfig(num_placements=8, seed=42, n_jobs=1)
    co = molecule("CO")

    slab = _make_triclinic_slab()
    slab_sites = _cluster_equivalent_sites(
        get_unified_sites(slab, material_type="slab", n_jobs=1),
        np.asarray(slab.cell, dtype=float),
    )
    assert {"atop", "bridge", "hollow"} <= {s.site_type for s in slab_sites}
    sym_slab = get_symmetry_aware_sites(
        slab, material_type="slab", raw_sites=slab_sites, n_jobs=1
    )
    assert sum(int(s.symmetry_multiplicity or 0) for s in sym_slab) == len(slab_sites)
    specs = enumerate_placement_specs(
        [co], slab, cfg, "[C-]#[O+]", 8, material_type="slab"
    )
    placed = [
        r
        for r, _ in generate_placements_from_specs(
            specs, [co], slab, cfg, material_type="slab", smiles="[C-]#[O+]"
        )
        if r is not None
    ]
    assert len(placed) == 8
    assert_placements_clash_free(
        placed, slab, material_type="slab", label="triclinic_slab"
    )

    porous = _make_triclinic_porous()
    p_sites = _cluster_equivalent_sites(
        get_unified_sites(porous, material_type="porous", n_jobs=1),
        np.asarray(porous.cell, dtype=float),
    )
    assert any(s.kind == "void" for s in p_sites)
    assert any(s.kind == "wall" for s in p_sites)
    sym_p = get_symmetry_aware_sites(
        porous, material_type="porous", raw_sites=p_sites, n_jobs=1
    )
    assert sum(int(s.symmetry_multiplicity or 0) for s in sym_p) == len(p_sites)
    p_specs = enumerate_placement_specs(
        [co], porous, cfg, "[C-]#[O+]", 8, material_type="porous"
    )
    p_placed = [
        r
        for r, _ in generate_placements_from_specs(
            p_specs, [co], porous, cfg, material_type="porous", smiles="[C-]#[O+]"
        )
        if r is not None
    ]
    assert len(p_placed) >= 6
    assert_placements_clash_free(
        p_placed, porous, material_type="porous", label="triclinic_porous"
    )


def test_standalone_2d_monolayers_graphene_and_mos2() -> None:
    """Graphene and MoS2 monolayers expose symmetric both-face sites under side_policy='all'."""
    g = graphene(size=(3, 3, 1), vacuum=10.0)
    g.set_pbc([True, True, False])
    sites_all = _cluster_equivalent_sites(
        get_unified_sites(g, material_type="slab", side_policy="all", n_jobs=1),
        np.asarray(g.cell, dtype=float),
    )
    sites_pos = _cluster_equivalent_sites(
        get_unified_sites(g, material_type="slab", side_policy="positive", n_jobs=1),
        np.asarray(g.cell, dtype=float),
    )
    sites_neg = _cluster_equivalent_sites(
        get_unified_sites(g, material_type="slab", side_policy="negative", n_jobs=1),
        np.asarray(g.cell, dtype=float),
    )
    assert len(sites_pos) == len(sites_neg) > 0
    assert len(sites_all) == len(sites_pos) + len(sites_neg)
    assert {"atop", "bridge", "hollow"} <= {s.site_type for s in sites_pos}

    # Topology plugin also detects 6-ring graphene hollows.
    topo_g = get_unified_sites(
        g,
        material_type="slab",
        site_generator="topology",
        side_policy="positive",
        n_jobs=1,
    )
    hex_hollows = [s for s in topo_g if s.site_type == "hollow" and s.hollow_order == 6]
    assert len(hex_hollows) == 9

    # MoS2 monolayer (puckered 2D dichalcogenide) enumerates & places on both faces.
    mos2 = mx2("MoS2", size=(3, 3, 1), vacuum=10.0)
    mos2.set_pbc([True, True, False])
    m_all = _cluster_equivalent_sites(
        get_unified_sites(mos2, material_type="slab", side_policy="all", n_jobs=1),
        np.asarray(mos2.cell, dtype=float),
    )
    assert any(float(s.normal[2]) > 0.5 for s in m_all)
    assert any(float(s.normal[2]) < -0.5 for s in m_all)
    cfg = AdsorptionConfig(num_placements=8, side_policy="all", seed=42, n_jobs=1)
    h2o = molecule("H2O")
    specs = enumerate_placement_specs([h2o], mos2, cfg, "O", 8, material_type="slab")
    placed = [
        r
        for r, _ in generate_placements_from_specs(
            specs, [h2o], mos2, cfg, material_type="slab", smiles="O"
        )
        if r is not None
    ]
    assert len(placed) == 8
    assert_placements_clash_free(placed, mos2, material_type="slab", label="mos2_2d")


def test_hollow_nanotube_exposes_both_inner_and_outer_wall_sites() -> None:
    """Open-ended hollow 0D nanotube keeps both inward-facing and outward-facing sites."""
    tube = _make_hollow_nanotube()
    sites = _cluster_equivalent_sites(
        get_unified_sites(tube, material_type="nanoparticle", n_jobs=1),
        np.asarray(tube.cell, dtype=float),
    )
    com = np.mean(tube.get_positions(), axis=0)
    radial_dots = [
        float(
            np.dot(
                s.normal[:2],
                (s.xyz[:2] - com[:2]) / max(np.linalg.norm(s.xyz[:2] - com[:2]), 1e-8),
            )
        )
        for s in sites
    ]
    assert any(d < -0.5 for d in radial_dots), "inner nanotube wall sites missing"
    assert any(d > 0.5 for d in radial_dots), "outer nanotube wall sites missing"
    cfg = AdsorptionConfig(num_placements=8, seed=42, n_jobs=1)
    h2 = molecule("H2")
    specs = enumerate_placement_specs(
        [h2], tube, cfg, "[H][H]", 8, material_type="nanoparticle"
    )
    placed = [
        r
        for r, _ in generate_placements_from_specs(
            specs, [h2], tube, cfg, material_type="nanoparticle", smiles="[H][H]"
        )
        if r is not None
    ]
    assert len(placed) == 8
    assert_placements_clash_free(
        placed, tube, material_type="nanoparticle", label="nanotube"
    )


def test_fcc110_rectangular_hollows_and_1x1_primitive_slabs() -> None:
    """Rectangular 1:sqrt(2) lattices yield 4-fold hollows; 4-layer fcc(110) exposes trough hollows; 1x1 keeps exact supports."""
    # Single-layer rectangular fcc(110) mesh (aspect ratio sqrt(2) ≈ 1.414)
    # verifies rectangular 4-fold hollow merging in site_topology.
    rect_sheet = fcc110("Pt", size=(2, 2, 1), vacuum=10.0)
    rect_sheet.set_pbc([True, True, False])
    rect_sites = _cluster_equivalent_sites(
        get_unified_sites(
            rect_sheet,
            material_type="slab",
            site_generator="topology",
            n_jobs=1,
        ),
        np.asarray(rect_sheet.cell, dtype=float),
    )
    fourfold = [
        s for s in rect_sites if s.site_type == "hollow" and s.hollow_order == 4
    ]
    assert len(fourfold) >= 4, "rectangular fcc(110) mesh missing 4-fold hollows"

    # On 4-layer fcc(110), the exposed 2nd-layer trough atom sits directly
    # beneath the rectangle center, so both auto (rolling_probe) and topology
    # (with exposed lower band) physically resolve 3-fold trough-wall hollows.
    slab110 = fcc110("Pt", size=(2, 2, 4), vacuum=10.0)
    slab110.set_pbc([True, True, False])
    for gen in ("auto", "topology"):
        sites = _cluster_equivalent_sites(
            get_unified_sites(
                slab110, material_type="slab", site_generator=gen, n_jobs=1
            ),
            np.asarray(slab110.cell, dtype=float),
        )
        hollows = [s for s in sites if s.site_type == "hollow"]
        assert len(hollows) >= 8, f"fcc(110)/{gen} missing trough hollows"
        assert {s.site_type for s in sites} >= {"atop", "bridge", "hollow"}

    # 1x1 primitive fcc(111) and fcc(100) keep valid bridge/hollow support distances.
    for builder, expected_ho in ((fcc111, 3), (fcc100, 4)):
        prim = builder("Pt", size=(1, 1, 3), vacuum=10.0)
        prim.set_pbc([True, True, False])
        sites = _cluster_equivalent_sites(
            get_unified_sites(prim, material_type="slab", n_jobs=1),
            np.asarray(prim.cell, dtype=float),
        )
        hollows = [
            s
            for s in sites
            if s.site_type == "hollow" and s.hollow_order == expected_ho
        ]
        assert hollows, f"1x1 {builder.__name__} missing {expected_ho}-fold hollow"
        # Exact shifted support distances are strictly > 0 (not collapsed to 0 by MIC!).
        for h in hollows:
            assert h.env_fingerprint[1] and all(b > 0 for b in h.env_fingerprint[1])


def test_monoatomic_zero_duplicates_and_co_no_both_poles_by_default() -> None:
    """Monoatomics emit 1 orientation per (site, z); CO and NO sample both poles by default."""
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    slab.set_pbc([True, True, False])
    cfg = AdsorptionConfig(seed=42, n_jobs=1)

    for sym, smi in (("H", "[H]"), ("O", "[O]")):
        atom = Atoms(sym, positions=[[0.0, 0.0, 0.0]])
        cap = estimate_placement_spec_capacity(
            [atom], slab, cfg, smi, material_type="slab"
        )
        specs = enumerate_placement_specs(
            [atom], slab, cfg, smi, n_desired=30, material_type="slab"
        )
        # 4 symmetry-unique sites on Pt(111) * 3 wall heights = 12 unique poses.
        assert cap == 12 and len(specs) == 12
        assert {s.tilt_deg for s in specs} == {0.0}
        assert {s.azimuth_deg for s in specs} == {0.0}
        placed = [
            r
            for r, _ in generate_placements_from_specs(
                specs, [atom], slab, cfg, material_type="slab", smiles=smi
            )
            if r is not None
        ]
        assert len(placed) == 12
        coords = np.asarray([p[0].positions[0] for p in placed], dtype=float)
        # Every materialized pose must be geometrically distinct.
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                assert float(np.linalg.norm(coords[i] - coords[j])) > 1e-3

    # CO and NO: both poles must appear under default AdsorptionConfig() without SMILES tags.
    for mol, smi, idx_a, idx_b in (
        (molecule("CO"), "[C-]#[O+]", 0, 1),
        (molecule("NO"), "[N]=O", 0, 1),
    ):
        specs = enumerate_placement_specs(
            [mol], slab, cfg, smi, n_desired=24, material_type="slab"
        )
        assert {s.face_flip for s in specs} == {False, True}
        placed = [
            r
            for r, _ in generate_placements_from_specs(
                specs, [mol], slab, cfg, material_type="slab", smiles=smi
            )
            if r is not None
        ]
        assert len(placed) == 24
        assert_placements_clash_free(placed, slab, material_type="slab", label=smi)
        a_down = sum(
            1 for a, _ in placed if a.positions[idx_a, 2] < a.positions[idx_b, 2] - 0.1
        )
        b_down = sum(
            1 for a, _ in placed if a.positions[idx_b, 2] < a.positions[idx_a, 2] - 0.1
        )
        assert a_down >= 4 and b_down >= 4, (
            f"{smi}: expected both poles, got {a_down} vs {b_down}"
        )


def test_bidentate_multi_binder_cycling_and_dissociative_o2_cl2() -> None:
    """Non-aromatic bidentates cycle all binders; dissociative O2/Cl2 succeed on Pt(111)/Cu(111)."""
    slab_pt = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    slab_pt.set_pbc([True, True, False])
    cfg = AdsorptionConfig(num_placements=16, seed=42, n_jobs=1)

    for smi in ("O=C(O)C(=O)O", "NCCN", "O=CO"):
        res = create_conformers_from_smiles(
            smi, config=AdsorptionConfig(num_conformers=1, seed=0)
        )
        assert res is not None
        confs, _ = res
        specs = enumerate_placement_specs(
            confs, slab_pt, cfg, smi, 16, material_type="slab"
        )
        sampled_binders = {
            s.en_atom_index for s in specs if s.en_atom_index is not None
        }
        assert len(sampled_binders) >= 2, (
            f"{smi}: expected multi-binder cycling, got {sampled_binders}"
        )
        placed = [
            r
            for r, _ in generate_placements_from_specs(
                specs, confs, slab_pt, cfg, material_type="slab", smiles=smi
            )
            if r is not None
        ]
        assert len(placed) >= 12
        assert_placements_clash_free(placed, slab_pt, material_type="slab", label=smi)

    # Dissociative O2 and Cl2 on dense Pt(111) and Cu(111).
    diss_cfg = AdsorptionConfig(
        num_placements=12, seed=42, n_jobs=1, enable_dissociative_placement=True
    )
    for metal in ("Pt", "Cu"):
        slab = fcc111(metal, size=(3, 3, 4), vacuum=10.0)
        slab.set_pbc([True, True, False])
        for mol, smi in ((molecule("O2"), "O=O"), (molecule("Cl2"), "ClCl")):
            specs = enumerate_placement_specs(
                [mol], slab, diss_cfg, smi, 12, material_type="slab"
            )
            placed = [
                r
                for r, _ in generate_placements_from_specs(
                    specs, [mol], slab, diss_cfg, material_type="slab", smiles=smi
                )
                if r is not None
            ]
            assert len(placed) >= 10, (
                f"dissociative {smi} on {metal}(111): only {len(placed)}/12"
            )
            assert_placements_clash_free(
                placed,
                slab,
                material_type="slab",
                label=f"dissoc_{smi}_{metal}",
            )
            r_ads = tabulated_radii(mol.get_chemical_symbols(), kind="covalent")
            min_sep = float(diss_cfg.connectivity_multiplier) * float(
                r_ads[0] + r_ads[1]
            )
            for placed_atoms, _desc in placed:
                delta = minimum_image_cartesian_delta(
                    placed_atoms.positions[1] - placed_atoms.positions[0],
                    np.asarray(slab.cell, dtype=float),
                    [True, True, False],
                )
                assert float(np.linalg.norm(delta)) > min_sep


def test_full_placement_so3_rotation_shift_invariance_and_pbc_straddling() -> None:
    """Rotating + shifting a slab preserves valid placement clearance distributions; PBC-edge bulky poses stay clash-free."""
    slab0 = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    slab0.set_pbc([True, True, False])
    rot = Rotation.from_euler("xyz", [29.0, 47.0, 63.0], degrees=True).as_matrix()
    slab1 = slab0.copy()
    c1 = np.asarray(slab0.cell, dtype=float) @ rot.T
    p1 = (
        np.asarray(slab0.get_positions(), dtype=float) @ rot.T
        + np.array([0.23, 0.37, 0.0]) @ c1
    )
    slab1.set_cell(c1, scale_atoms=False)
    slab1.set_positions(p1)
    slab1.wrap()

    cfg = AdsorptionConfig(num_placements=12, seed=42, n_jobs=1)
    bz = molecule("C6H6")
    records: dict[str, list[tuple[str, float, float]]] = {}
    straddles_pbc = False
    for label, slab in (("base", slab0), ("rotated_shifted", slab1)):
        specs = enumerate_placement_specs(
            [bz], slab, cfg, "c1ccccc1", 12, material_type="slab"
        )
        placed = [
            r
            for r, _ in generate_placements_from_specs(
                specs, [bz], slab, cfg, material_type="slab", smiles="c1ccccc1"
            )
            if r is not None
        ]
        assert len(placed) == 12
        assert_placements_clash_free(
            placed, slab, material_type="slab", label=f"so3_{label}"
        )
        cell_inv = np.linalg.inv(np.asarray(slab.cell, dtype=float))
        summary: list[tuple[str, float, float]] = []
        for ads, desc in placed:
            ok, min_d, reason = check_initial_placement_distance(
                ads, slab, material_type="slab"
            )
            assert ok, reason
            summary.append((str(desc.site_type), float(min_d), float(desc.z_offset)))
            frac = np.asarray(ads.get_positions(), dtype=float) @ cell_inv
            if bool(np.any(frac[:, :2] < 0.0) or np.any(frac[:, :2] >= 1.0)):
                straddles_pbc = True
        records[label] = summary

    assert straddles_pbc, "expected at least one benzene pose to straddle [0, 1) PBC"
    base_rec, rot_rec = records["base"], records["rotated_shifted"]
    assert Counter(st for st, _, _ in base_rec) == Counter(st for st, _, _ in rot_rec)
    # Site tangent_basis is lab-projected, so benzene's discrete in-plane azimuths
    # phase-shift relative to the rotated Pt(111) lattice (≤0.2 Å steric shift).
    np.testing.assert_allclose(
        sorted(d for _, d, _ in base_rec),
        sorted(d for _, d, _ in rot_rec),
        atol=0.2,
    )
    np.testing.assert_allclose(
        sorted(z for _, _, z in base_rec),
        sorted(z for _, _, z in rot_rec),
        atol=0.2,
    )

    # Azimuth-independent monoatomic O must preserve sorted (min_d, z_offset) to <1e-2 Å.
    atom_o = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    o_records: dict[str, list[tuple[str, float, float]]] = {}
    for label, slab in (("base", slab0), ("rotated_shifted", slab1)):
        o_specs = enumerate_placement_specs(
            [atom_o], slab, cfg, "[O]", 12, material_type="slab"
        )
        o_placed = [
            r
            for r, _ in generate_placements_from_specs(
                o_specs, [atom_o], slab, cfg, material_type="slab", smiles="[O]"
            )
            if r is not None
        ]
        assert len(o_placed) == 12
        assert_placements_clash_free(
            o_placed, slab, material_type="slab", label=f"so3_O_{label}"
        )
        o_records[label] = [
            (
                str(desc.site_type),
                float(
                    check_initial_placement_distance(ads, slab, material_type="slab")[1]
                ),
                float(desc.z_offset),
            )
            for ads, desc in o_placed
        ]
    assert Counter(st for st, _, _ in o_records["base"]) == Counter(
        st for st, _, _ in o_records["rotated_shifted"]
    )
    np.testing.assert_allclose(
        sorted(d for _, d, _ in o_records["base"]),
        sorted(d for _, d, _ in o_records["rotated_shifted"]),
        atol=1e-2,
    )
    np.testing.assert_allclose(
        sorted(z for _, _, z in o_records["base"]),
        sorted(z for _, _, z in o_records["rotated_shifted"]),
        atol=1e-2,
    )


def test_config_explicit_overrides_auto_knobs() -> None:
    """Explicit flat_aromatic_parallel_fraction overrides adaptive mode; explicit XY ranges act verbatim."""
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    slab.set_pbc([True, True, False])
    bz = molecule("C6H6")
    # Default adaptive_parallel_fraction=True is overridden directly by explicit float=0.0.
    cfg = AdsorptionConfig(flat_aromatic_parallel_fraction=0.0, seed=42, n_jobs=1)
    assert cfg.adaptive_parallel_fraction is True
    specs = enumerate_placement_specs(
        [bz], slab, cfg, "c1ccccc1", 12, material_type="slab"
    )
    assert specs and all(s.orientation_type != "parallel" for s in specs)

    # Explicit placement_x_range is respected verbatim (not widened to footprint).
    cfg_xy = AdsorptionConfig(
        placement_x_range=(-0.15, 0.15), placement_y_range=(-0.25, 0.25)
    )
    xr, yr, _ = clash_bounds_for_adsorbate(
        bz, cfg_xy, z_window=2.0, footprint_radius=2.5
    )
    assert xr == (-0.15, 0.15)
    assert yr == (-0.25, 0.25)
