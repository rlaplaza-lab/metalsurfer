"""Consolidated golden-baseline, invariance, chemistry, and adsorbate suite.

Guards default ``site_generator="auto"`` across 37 ordered and disordered
substrates (13 slabs, 13 nanoparticles, 11 porous frameworks), SO(3) rotation
and periodic origin-shift invariance, small-perturbation stability, exact
crystallographic chemistry, and an 8-adsorbate x 8-substrate + dissociative
end-to-end placement grid — all running in PR CI (``quick``).

Refresh committed baselines only after verifying physical & chemical sense::

    PYTHONPATH=. python tests/placement/site_baseline_audit.py --update
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from metalsurfer.config import AdsorptionConfig
from metalsurfer.placement._material import material_aware_pbc
from metalsurfer.placement.generators import (
    enumerate_placement_specs,
    generate_placements_from_specs,
)
from metalsurfer.placement.site_coords import (
    mic_support_positions,
)
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
    get_symmetry_aware_sites,
    get_unified_sites,
)

from ._site_systems import (
    BASELINE_AUDIT_SYSTEMS,
    SiteSystem,
    make_fe100_slab,
    make_pillared_slit_pore_porous,
    make_pt75_marks_decahedron_np,
    make_pt100_slab,
    make_pt211_stepped_slab,
    make_pt_cu_coreshell_disordered_np,
    make_regular_slab,
    make_sio_dual_channel_porous,
    make_tio2_110_o_vacancy_slab,
    make_tio2_110_slab,
)
from .site_baseline_audit import (
    BASELINE_PATH,
    assert_site_invariants,
    diff_baseline_record,
    load_committed_baselines,
    measure_system_baseline,
)

_COMMITTED = load_committed_baselines(BASELINE_PATH)
_SYSTEMS_BY_NAME = {s.name: s for s in BASELINE_AUDIT_SYSTEMS}


def _make_pme3() -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CP(C)C"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    pos = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    return Atoms(syms, positions=pos)


def _rotate_and_shift(atoms: Atoms, material_type: str, rot: np.ndarray) -> Atoms:
    out = atoms.copy()
    pos = np.asarray(out.get_positions(), dtype=float)
    cell = np.asarray(out.get_cell(), dtype=float)
    if material_type == "nanoparticle":
        com = pos.mean(axis=0)
        out.set_positions((pos - com) @ rot.T + com + np.array([1.37, -2.19, 0.83]))
        out.center(vacuum=8.0)
        return out
    c_new = cell @ rot.T
    p_new = pos @ rot.T
    if material_type == "porous":
        p_new = p_new + np.array([0.17, 0.31, 0.43]) @ c_new
    elif material_type == "slab":
        p_new = p_new + np.array([0.17, 0.31, 0.0]) @ c_new
    out.set_cell(c_new, scale_atoms=False)
    out.set_positions(p_new)
    if material_type in ("porous", "slab"):
        out.wrap()
    return out


# ---------------------------------------------------------------------------
# 1. Golden 37-system baseline & universal physical invariants
# ---------------------------------------------------------------------------


def test_site_baseline_json_matches_catalog_keys() -> None:
    expected = {s.name for s in BASELINE_AUDIT_SYSTEMS}
    committed = set(_COMMITTED)
    assert committed == expected, (
        f"Baseline catalog mismatch: missing={sorted(expected - committed)} "
        f"extra={sorted(committed - expected)}"
    )


@pytest.mark.parametrize("system", BASELINE_AUDIT_SYSTEMS, ids=lambda s: s.name)
def test_site_baseline_physics_and_snapshot(system: SiteSystem) -> None:
    record, sites, atoms, _dt_ms = measure_system_baseline(system)
    label = f"{system.name} ({system.material_type}/{system.order})"
    assert_site_invariants(
        sites, atoms, system.material_type, label=label, check_motif_geometry=True
    )

    out_ok = int(record["clearance_outward_ok"])
    out_tot = int(record["clearance_outward_total"])
    assert out_tot > 0, label
    max_non_outward = 1 if system.name == "tio2_110_o_vacancy_slab" else 0
    assert out_tot - out_ok <= max_non_outward, (
        f"{label}: physical clearance outwardness {out_ok}/{out_tot}"
    )
    assert int(record["exposed_covered"]) == int(record["exposed_total"]), (
        f"{label}: exposed coverage {record['exposed_covered']}/{record['exposed_total']}"
    )
    assert record["sym_total"] is not None and int(record["sym_total"]) > 0, (
        f"{label}: symmetry analysis must succeed"
    )
    assert record["sym_mult_ok"] is True, f"{label}: symmetry multiplicity mismatch"

    diffs = diff_baseline_record(_COMMITTED[system.name], record, float_atol=1e-3)
    assert not diffs, (
        f"{system.name} drifted from committed baseline ({BASELINE_PATH.name}): "
        + "; ".join(diffs)
        + "\nInspect physics first, then refresh with: "
        "PYTHONPATH=. python tests/placement/site_baseline_audit.py --update"
    )


# ---------------------------------------------------------------------------
# 2. SO(3) rotation, translation, origin-shift invariance & perturbation stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "pt111_slab",
        "pt100_slab",
        "tio2_110_oxide_slab",
        "pt211_stepped_slab",
        "pt_kinked_high_disorder_slab",
        "tio2_110_o_vacancy_slab",
        "au13_np",
        "au55_np",
        "pt4_square_2d_np",
        "pt75_marks_decahedron_np",
        "tio2_nanocluster_np",
        "sio_channel_porous",
    ],
)
def test_so3_rotation_and_origin_shift_invariance(name: str) -> None:
    """Arbitrary 3D Euler rotation + translation/shift preserves sites and normals."""
    system = _SYSTEMS_BY_NAME[name]
    rot = Rotation.from_euler("xyz", [37.0, 53.0, 71.0], degrees=True).as_matrix()
    a0 = system.factory()
    a1 = _rotate_and_shift(a0, system.material_type, rot)

    s0 = _cluster_equivalent_sites(
        get_unified_sites(a0, material_type=system.material_type, n_jobs=1),
        np.asarray(a0.cell, dtype=float),
    )
    s1 = _cluster_equivalent_sites(
        get_unified_sites(a1, material_type=system.material_type, n_jobs=1),
        np.asarray(a1.cell, dtype=float),
    )
    assert Counter(str(s.site_type) for s in s0) == Counter(
        str(s.site_type) for s in s1
    ), name
    assert Counter(int(s.hollow_order) for s in s0 if s.site_type == "hollow") == (
        Counter(int(s.hollow_order) for s in s1 if s.site_type == "hollow")
    ), name

    # Verify rotated positions and normals match in the rotated frame.
    p0 = np.asarray(a0.get_positions(), dtype=float)
    p1 = np.asarray(a1.get_positions(), dtype=float)
    c1 = np.asarray(a1.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(system.material_type), dtype=bool)
    offset = (
        p1.mean(axis=0) - (p0.mean(axis=0) @ rot.T)
        if system.material_type == "nanoparticle"
        else (
            np.array([0.17, 0.31, 0.43]) @ c1
            if system.material_type == "porous"
            else np.array([0.17, 0.31, 0.0]) @ c1
        )
    )
    xyz1 = np.asarray([s.xyz for s in s1], dtype=float)
    nrm1 = np.asarray([s.normal for s in s1], dtype=float)
    types1 = [str(s.site_type) for s in s1]
    inv_c1 = (
        np.linalg.inv(c1) if np.any(pbc) and abs(np.linalg.det(c1)) > 1e-12 else None
    )

    matched_wall: set[int] = set()
    for site in s0:
        target_xyz = np.asarray(site.xyz, dtype=float) @ rot.T + offset
        target_nrm = np.asarray(site.normal, dtype=float) @ rot.T
        delta = xyz1 - target_xyz
        if inv_c1 is not None:
            frac = delta @ inv_c1
            frac[:, pbc] -= np.round(frac[:, pbc])
            delta = frac @ c1
        dists = np.linalg.norm(delta, axis=1)
        same_type = np.array(
            [
                t == str(site.site_type) and s1[idx].hollow_order == site.hollow_order
                for idx, t in enumerate(types1)
            ],
            dtype=bool,
        )
        if site.kind == "wall":
            if name == "sio_channel_porous":
                # Isolated Si-O / Si-Si bonds have axisymmetric unblocked cylinders
                # with equal-openness normals; verify exact position bijection.
                assert float(np.min(dists[same_type])) < 0.05, name
                continue
            dots = nrm1 @ target_nrm
            # Stoichiometric TiO2(110) must meet strict SO(3) tolerances (0.05 Å, >0.995).
            is_defect_oxide = name in ("tio2_110_o_vacancy_slab", "tio2_nanocluster_np")
            d_tol = 0.15 if is_defect_oxide else 0.05
            dot_tol = 0.85 if is_defect_oxide else 0.995
            cand = np.flatnonzero(same_type & (dists < d_tol) & (dots > dot_tol))
            unused = [int(c) for c in cand if int(c) not in matched_wall]
            assert unused, (
                f"{name}: rotated wall site ({site.site_type}) missing 1-to-1 match "
                f"(min_d={float(np.min(dists[same_type])):.4f})"
            )
            best = min(unused, key=lambda idx: (float(dists[idx]), -float(dots[idx])))
            matched_wall.add(best)
        else:
            # Periodic 1D channel ridge midpoints can shift by half a ring pitch
            # along the channel axis while remaining strictly centered on the axis.
            assert bool(np.any(same_type)), name
            axis_dir = (c1[2] / np.linalg.norm(c1[2])).reshape(3)
            perp = delta[same_type] - np.outer(delta[same_type] @ axis_dir, axis_dir)
            assert float(np.min(np.linalg.norm(perp, axis=1))) < 0.05, name


@pytest.mark.parametrize(
    "name",
    ["pt111_slab", "pt100_slab", "au13_np", "sio_channel_porous"],
)
def test_small_perturbation_stability(name: str) -> None:
    """A 0.02 Å thermal rattle preserves exact wall site counts and hollow orders."""
    system = _SYSTEMS_BY_NAME[name]
    base = system.factory()
    rattled = base.copy()
    rattled.rattle(0.02, seed=77)
    s0 = _cluster_equivalent_sites(
        get_unified_sites(base, material_type=system.material_type, n_jobs=1),
        np.asarray(base.cell, dtype=float),
    )
    s1 = _cluster_equivalent_sites(
        get_unified_sites(rattled, material_type=system.material_type, n_jobs=1),
        np.asarray(rattled.cell, dtype=float),
    )
    w0 = Counter(str(s.site_type) for s in s0 if s.kind == "wall")
    w1 = Counter(str(s.site_type) for s in s1 if s.kind == "wall")
    assert w0 == w1, name
    assert Counter(int(s.hollow_order) for s in s0 if s.site_type == "hollow") == (
        Counter(int(s.hollow_order) for s in s1 if s.site_type == "hollow")
    ), name
    if system.material_type == "porous":
        assert sum(1 for s in s1 if s.kind == "void") >= 3, name


# ---------------------------------------------------------------------------
# 3. Strict crystallographic & catalytic chemistry checks
# ---------------------------------------------------------------------------


def test_canonical_slab_crystallography_fcc_hcp_fourfold_and_step() -> None:
    """Exact fcc/hcp hollow split on Pt(111), 4-fold squares on (100), tilted Pt(211) steps."""
    # Pt(111): 9 fcc + 9 hcp hollows, exact triangle centroids & +z normals.
    pt111 = make_regular_slab()
    pos = np.asarray(pt111.get_positions(), dtype=float)
    cell = np.asarray(pt111.get_cell(), dtype=float)
    pbc = np.array([True, True, False], dtype=bool)
    inv_c = np.linalg.inv(cell)
    sites111 = get_unified_sites(pt111, material_type="slab", n_jobs=1)
    hollows = [s for s in sites111 if s.site_type == "hollow"]
    assert len(hollows) == 18
    top_z = float(np.max(pos[:, 2]))
    second_layer = pos[(pos[:, 2] < top_z - 1.0) & (pos[:, 2] > top_z - 3.5)]
    n_hcp = n_fcc = 0
    for h in hollows:
        assert np.allclose(h.normal, [0.0, 0.0, 1.0], atol=1e-10)
        supp = mic_support_positions(h.xyz, pos, h.slab_indices, cell=cell, pbc=pbc)
        np.testing.assert_allclose(h.xyz, np.mean(supp, axis=0), atol=1e-10)
        d_sub = second_layer - np.asarray(h.xyz, dtype=float)
        frac = d_sub @ inv_c
        frac[:, :2] -= np.round(frac[:, :2])
        d_xy = np.linalg.norm((frac @ cell)[:, :2], axis=1)
        if float(np.min(d_xy)) < 0.15:
            n_hcp += 1
        elif float(np.min(d_xy)) > 0.50:
            n_fcc += 1
    assert n_hcp == 9 and n_fcc == 9
    sym111 = get_symmetry_aware_sites(pt111, material_type="slab", raw_sites=sites111)
    assert sum(1 for s in sym111 if s.site_type == "hollow") == 2

    # Pt(100) & Fe(100): exact 4-fold square centers, +z normals, zero diagonal bridges.
    for factory in (make_pt100_slab, make_fe100_slab):
        slab = factory()
        s_pos = np.asarray(slab.get_positions(), dtype=float)
        s_cell = np.asarray(slab.get_cell(), dtype=float)
        sites = get_unified_sites(slab, material_type="slab", n_jobs=1)
        h4 = [s for s in sites if s.site_type == "hollow"]
        assert len(h4) == 9 and all(h.hollow_order == 4 for h in h4)
        for h in h4:
            assert np.allclose(h.normal, [0.0, 0.0, 1.0], atol=1e-10)
            supp = mic_support_positions(
                h.xyz, s_pos, h.slab_indices, cell=s_cell, pbc=pbc
            )
            np.testing.assert_allclose(h.xyz, np.mean(supp, axis=0), atol=1e-10)
        bridges = [s for s in sites if s.site_type == "bridge"]
        assert len(bridges) == 18

    # Pt(211) stepped slab: step-edge atops tilt away from +z.
    pt211 = make_pt211_stepped_slab()
    sites211 = get_unified_sites(pt211, material_type="slab", n_jobs=1)
    tilted_atops = [
        s
        for s in sites211
        if s.site_type == "atop"
        and 0.05 < float(np.linalg.norm(np.asarray(s.normal)[:2])) < 0.9
        and float(s.normal[2]) > 0.4
    ]
    assert len(tilted_atops) >= 3


def test_tio2_oxide_and_o_vacancy_chemistry() -> None:
    """Stoichiometric TiO2(110) blocks occluded Ti-Ti under O_br; O vacancy exposes it."""
    stoich = make_tio2_110_slab()
    vac = make_tio2_110_o_vacancy_slab()

    def _ti_ti_bridge_pairs(atoms: Atoms) -> set[tuple[int, ...]]:
        syms = list(atoms.get_chemical_symbols())
        sites = get_unified_sites(atoms, material_type="slab", n_jobs=1)
        return {
            tuple(sorted(s.slab_indices))
            for s in sites
            if s.site_type == "bridge"
            and tuple(sorted(syms[i] for i in s.slab_indices)) == ("Ti", "Ti")
        }

    stoich_sites = get_unified_sites(stoich, material_type="slab", n_jobs=1)
    syms_st = list(stoich.get_chemical_symbols())
    atop_elems = {
        syms_st[s.slab_indices[0]] for s in stoich_sites if s.site_type == "atop"
    }
    assert {"Ti", "O"} <= atop_elems
    assert len(_ti_ti_bridge_pairs(vac)) > len(_ti_ti_bridge_pairs(stoich))


def test_nanoparticle_and_porous_structural_chemistry() -> None:
    """Core-shell zero core leaks, Marks re-entrant grooves, bimodal voids, slit walls."""
    # Core-shell Pt@Cu NP: 6 buried Pt core atoms receive zero sites.
    cs = make_pt_cu_coreshell_disordered_np()
    pos_cs = np.asarray(cs.get_positions(), dtype=float)
    core_idx = set(
        np.nonzero(np.linalg.norm(pos_cs - pos_cs.mean(axis=0), axis=1) < 2.2)[
            0
        ].tolist()
    )
    assert len(core_idx) == 6
    cs_sites = get_unified_sites(cs, material_type="nanoparticle", n_jobs=1)
    assert not [s for s in cs_sites if any(i in core_idx for i in s.slab_indices)]

    # Pt75 Marks decahedron: >= 20 non-hull (re-entrant groove/facet) atop atoms.
    dec = make_pt75_marks_decahedron_np()
    hull_v = set(
        ConvexHull(np.asarray(dec.get_positions(), dtype=float)).vertices.tolist()
    )
    dec_sites = get_unified_sites(dec, material_type="nanoparticle", n_jobs=1)
    non_hull_atops = {
        int(s.slab_indices[0]) for s in dec_sites if s.site_type == "atop"
    } - hull_v
    assert len(non_hull_atops) >= 20

    # Dual-channel porous: voids appear strictly inside the wide channel.
    dual = make_sio_dual_channel_porous()
    dual_voids = [
        s
        for s in get_unified_sites(dual, material_type="porous", n_jobs=1)
        if s.kind == "void"
    ]
    assert len(dual_voids) >= 10
    for v in dual_voids:
        xyz = np.asarray(v.xyz, dtype=float)
        assert abs(xyz[0] - 5.7) < 3.5 and abs(xyz[1] - 5.7) < 3.5

    # Pillared 2D slit pore: balanced opposing +z/-z walls plus mid-slit voids.
    slit = make_pillared_slit_pore_porous()
    slit_sites = get_unified_sites(slit, material_type="porous", n_jobs=1)
    wall = [s for s in slit_sites if s.kind == "wall"]
    voids = [s for s in slit_sites if s.kind == "void"]
    assert sum(1 for s in wall if float(s.normal[2]) > 0.5) >= 50
    assert sum(1 for s in wall if float(s.normal[2]) < -0.5) >= 50
    assert len(voids) >= 10
    assert all(3.5 <= float(v.xyz[2]) <= 6.9 for v in voids)


# ---------------------------------------------------------------------------
# 4. End-to-end 8-adsorbate x 8-substrate + dissociative placement matrix
# ---------------------------------------------------------------------------


def test_multi_adsorbate_end_to_end_placement_matrix() -> None:
    """Default pipeline yields valid, clash-free poses across 8 adsorbates x 8 substrates."""
    ads_map: dict[str, tuple[Atoms, str]] = {
        "H": (Atoms("H", positions=[[0.0, 0.0, 0.0]]), "[H]"),
        "CO": (molecule("CO"), "[C-]#[O+]"),
        "H2O": (molecule("H2O"), "O"),
        "CO2": (molecule("CO2"), "O=C=O"),
        "C2H4": (molecule("C2H4"), "C=C"),
        "CH4": (molecule("CH4"), "C"),
        "C6H6": (molecule("C6H6"), "c1ccccc1"),
        "PMe3": (_make_pme3(), "CP(C)C"),
    }
    open_substrates = (
        "pt111_slab",
        "tio2_110_o_vacancy_slab",
        "pt_kinked_high_disorder_slab",
        "pt75_marks_decahedron_np",
        "tio2_nanocluster_np",
    )
    porous_substrates = (
        "sio_dual_channel_porous",
        "sio2_zeolite_porous",
        "rubtak01_mof_porous",
    )
    cfg = AdsorptionConfig(num_placements=12, seed=42, n_jobs=1)

    from metalsurfer.placement.geometry import check_initial_placement_distance
    from metalsurfer.placement.site_context import site_context_for_sampling
    from metalsurfer.workflow.placement_fill import fill_materialized_placements

    for sname in open_substrates + porous_substrates:
        system = _SYSTEMS_BY_NAME[sname]
        slab = system.factory()
        sub_pos = np.asarray(slab.get_positions(), dtype=float)
        z_floor = float(np.min(sub_pos[:, 2])) - 0.5
        site_ctx = site_context_for_sampling(
            slab, cfg, None, material_type=system.material_type
        )

        for aname, (mol, smi) in ads_map.items():
            fill = fill_materialized_placements(
                conformers=[mol],
                slab_for_sites=slab,
                config=cfg,
                smiles=smi,
                site_context=site_ctx,
                slab_atoms=slab,
                calculator=None,
                material_type=system.material_type,
                conformer_energies=[0.0],
            )
            placed = [
                (combined[len(slab) :], desc)
                for combined, desc in zip(fill.combined, fill.descriptors, strict=True)
            ]
            types = {str(desc.site_type) for _, desc in placed}

            if sname in open_substrates:
                assert len(placed) == 12, f"{sname}/{aname}: got {len(placed)}/12"
                assert len(types) == 3, f"{sname}/{aname}: types={types}"
            else:
                min_ok = 12 if aname in ("H", "CO", "H2O", "CO2", "C2H4", "CH4") else 8
                assert len(placed) >= min_ok, f"{sname}/{aname}: got {len(placed)}/12"
                if aname in ("H", "CO", "H2O", "CO2", "C2H4", "CH4"):
                    assert len(types) >= 3, f"{sname}/{aname}: types={types}"

            for placed_mol, _desc in placed:
                ads_xyz = np.asarray(placed_mol.get_positions(), dtype=float)
                assert len(ads_xyz) == len(mol), f"{sname}/{aname}: wrong atom count"
                assert np.all(np.isfinite(ads_xyz)), f"{sname}/{aname}: non-finite pose"
                if system.material_type == "slab":
                    assert float(np.min(ads_xyz[:, 2])) > z_floor, (
                        f"{sname}/{aname}: adsorbate buried below slab bottom"
                    )
                dist_ok, min_d, reason = check_initial_placement_distance(
                    placed_mol,
                    slab,
                    min_distance=cfg.min_initial_distance,
                    min_contact_ratio=cfg.min_contact_ratio,
                    material_type=system.material_type,
                )
                assert dist_ok, (
                    f"{sname}/{aname}: initial distance gate failed "
                    f"({reason}, min_d={min_d:.3f})"
                )
                max_d = (
                    5.5
                    if str(_desc.site_type) == "pore"
                    else float(cfg.binding_distance_threshold)
                )
                assert min_d <= max_d, (
                    f"{sname}/{aname}: detached pose min_d={min_d:.2f} "
                    f"(site_type={_desc.site_type})"
                )

    # Dissociative H2 placement on both slab and non-convex Marks decahedron NP.
    from metalsurfer._geom_pbc import minimum_image_cartesian_delta
    from metalsurfer.placement.cutoffs import tabulated_radii
    from metalsurfer.placement.geometry import check_initial_placement_distance

    h2 = molecule("H2")
    r_h = float(tabulated_radii(["H"], kind="covalent")[0])
    min_hh_sep = float(cfg.connectivity_multiplier) * 2.0 * r_h
    diss_cfg = AdsorptionConfig(
        num_placements=6,
        seed=42,
        n_jobs=1,
        enable_dissociative_placement=True,
    )
    for sname in ("pt111_slab", "pt75_marks_decahedron_np"):
        system = _SYSTEMS_BY_NAME[sname]
        slab = system.factory()
        pbc = material_aware_pbc(system.material_type)
        specs = enumerate_placement_specs(
            [h2],
            slab,
            diss_cfg,
            "[H][H]",
            6,
            seed=42,
            material_type=system.material_type,
        )
        out = generate_placements_from_specs(
            specs,
            [h2],
            slab,
            diss_cfg,
            material_type=system.material_type,
            smiles="[H][H]",
        )
        placed = [item[0] for item in out if item[0] is not None]
        assert len(placed) >= 5, f"dissociative H2 on {sname}: got {len(placed)}/6"
        for placed_mol, _desc in placed:
            dist_ok, min_d, reason = check_initial_placement_distance(
                placed_mol,
                slab,
                min_distance=diss_cfg.min_initial_distance,
                min_contact_ratio=diss_cfg.min_contact_ratio,
                material_type=system.material_type,
            )
            assert dist_ok, f"dissociative H2 on {sname}: {reason} (min_d={min_d:.3f})"
            hh_delta = minimum_image_cartesian_delta(
                placed_mol.positions[1] - placed_mol.positions[0],
                np.asarray(slab.cell, dtype=float),
                pbc,
            )
            assert float(np.linalg.norm(hh_delta)) > min_hh_sep, (
                f"dissociative H2 on {sname}: fragments still bonded"
            )


def _make_tight_sio_channel() -> Atoms:
    """Periodic Si-O channel with ~1.44 Å mid-layer clearance (0 voids at 1.5 Å, open at 1.0 Å)."""
    lx, ly, lz = 7.4, 7.4, 7.8
    cx, cy = lx / 2.0, ly / 2.0
    r_o, r_si = 1.65, 3.27  # mid-layer clearance = sqrt(1.65^2 + 1.3^2) - 0.66 = 1.44 Å
    dirs = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    symbols: list[str] = []
    positions: list[list[float]] = []
    for z in (1.3, 3.9, 6.5):
        for dx, dy in dirs:
            symbols.extend(["Si", "O"])
            positions.append([cx + r_si * dx, cy + r_si * dy, z])
            positions.append([cx + r_o * dx, cy + r_o * dy, z])
        for fx, fy in ((0.7, 0.7), (0.7, 6.7), (6.7, 0.7), (6.7, 6.7)):
            symbols.append("Si")
            positions.append([fx, fy, z])
    return Atoms(symbols=symbols, positions=positions, cell=[lx, ly, lz], pbc=True)


def _make_camphor() -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CC1(C)C2CCC1(C)C(=O)C2"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    pos = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    return Atoms(syms, positions=pos)


def test_adsorbate_aware_auto_void_clearance() -> None:
    """Auto site_void_min_clearance=None adapts pores to adsorbate size; explicit float overrides."""
    from metalsurfer.placement.generators import _adsorbate_auto_void_clearance_bounds
    from metalsurfer.placement.site_context import site_context_for_sampling

    h2 = molecule("H2")
    pme3 = _make_pme3()
    camphor = _make_camphor()

    # 1. Monotone physical cross-section bounds: H2 < PMe3 < camphor.
    h2_cyl, _ = _adsorbate_auto_void_clearance_bounds([h2], min_contact_ratio=0.8)
    pme3_cyl, _ = _adsorbate_auto_void_clearance_bounds([pme3], min_contact_ratio=0.8)
    cam_cyl, _ = _adsorbate_auto_void_clearance_bounds([camphor], min_contact_ratio=0.8)
    assert h2_cyl == pytest.approx(1.0, abs=1e-6)
    assert 2.0 < pme3_cyl < cam_cyl

    # 2. Tight ~1.15 Å channel: 0 voids at standalone 1.5 Å, unlocked automatically
    # for H2 under auto (site_void_min_clearance=None), skipped for bulky PMe3,
    # and blocked when user explicitly pins site_void_min_clearance=1.5.
    tight = _make_tight_sio_channel()
    standalone_voids = [
        s
        for s in get_unified_sites(tight, material_type="porous", n_jobs=1)
        if s.kind == "void"
    ]
    assert not standalone_voids

    auto_cfg = AdsorptionConfig(num_placements=8, seed=42, n_jobs=1)
    assert auto_cfg.site_void_min_clearance is None
    h2_specs = enumerate_placement_specs(
        [h2], tight, auto_cfg, "[H][H]", 8, seed=42, material_type="porous"
    )
    assert any(sp.site_type == "pore" for sp in h2_specs), (
        "Expected auto void clearance to unlock tight ~1.15 Å pore for H2"
    )
    h2_placed = [
        item[0]
        for item in generate_placements_from_specs(
            h2_specs, [h2], tight, auto_cfg, material_type="porous", smiles="[H][H]"
        )
        if item[0] is not None
    ]
    assert len(h2_placed) >= 4

    pme3_tight_specs = enumerate_placement_specs(
        [pme3], tight, auto_cfg, "CP(C)C", 8, seed=42, material_type="porous"
    )
    assert all(sp.site_type != "pore" for sp in pme3_tight_specs), (
        "Bulky PMe3 must not auto-lower void clearance into a 1.15 Å pore"
    )

    pinned_cfg = AdsorptionConfig(
        num_placements=8, seed=42, n_jobs=1, site_void_min_clearance=1.5
    )
    h2_pinned_specs = enumerate_placement_specs(
        [h2], tight, pinned_cfg, "[H][H]", 8, seed=42, material_type="porous"
    )
    assert all(sp.site_type != "pore" for sp in h2_pinned_specs), (
        "Explicit site_void_min_clearance=1.5 must override auto-widening"
    )

    # 3. Real MFI zeolite (voids 1.50..3.34 Å): bulky PMe3 and camphor under auto
    # filter out narrow voids below their cross-section bound while reusing the
    # standard 1.5 Å substrate SiteContext.
    zeolite = _SYSTEMS_BY_NAME["sio2_zeolite_porous"].factory()
    ctx = site_context_for_sampling(zeolite, auto_cfg, material_type="porous")
    for mol, smi, bound in (
        (pme3, "CP(C)C", pme3_cyl),
        (camphor, "CC1(C)C2CCC1(C)C(=O)C2", cam_cyl),
    ):
        specs = enumerate_placement_specs(
            [mol],
            zeolite,
            auto_cfg,
            smi,
            24,
            site_context=ctx,
            seed=42,
            material_type="porous",
        )
        pore_clearances = [
            float(ctx.sites[sp.site_index].clearance or 0.0)
            for sp in specs
            if sp.site_type == "pore"
        ]
        assert pore_clearances, f"Expected wide pore specs for {smi}"
        assert min(pore_clearances) >= bound - 1e-6, (
            f"{smi}: sampled narrow pore clearance {min(pore_clearances):.3f} < {bound:.3f}"
        )
