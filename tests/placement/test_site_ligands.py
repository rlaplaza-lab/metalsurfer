"""Ligand atop/bridge sites under periodic boundaries."""

import numpy as np
from ase import Atoms

from metalsurfer.placement.site_ligands import (
    drop_sites_near_catalog,
    ligand_local_sites,
)


def test_ligand_bridge_uses_mic_neighbor_across_the_cell_face():
    """A ligand near +a bonds to the substrate atom just inside a=0."""
    cell = np.diag([8.0, 8.0, 16.0])
    substrate = Atoms(
        "Ru2",
        positions=[[0.15, 4.0, 5.0], [2.35, 4.0, 5.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    ligand = Atoms(
        "C", positions=[[7.25, 4.0, 7.0]], cell=cell, pbc=substrate.get_pbc()
    )
    full = substrate + ligand
    sites = ligand_local_sites(substrate, full, material_type="slab")
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert bridges, "MIC neighbour across +a must produce a ligand–metal bridge"
    assert all(0 in s.slab_indices for s in bridges)
    assert all(1 not in s.slab_indices for s in bridges)
    atop = [s for s in sites if s.site_type == "atop"]
    assert atop
    assert float(atop[0].normal[2]) > 0.5
    # Ru1 sits in +x from the midpoint so b_norm is blocked; fallback emits exposed +z.
    np.testing.assert_allclose(bridges[0].normal, [0.0, 0.0, 1.0], atol=1e-6)

    # When b_norm is unblocked (ligand leans along +y away from Ru1), b_norm is orthogonal to M-L.
    full_clear = substrate + Atoms(
        "C", positions=[[0.15, 4.9, 7.0]], cell=cell, pbc=substrate.get_pbc()
    )
    bridges_clear = [
        s
        for s in ligand_local_sites(substrate, full_clear, material_type="slab")
        if s.site_type == "bridge"
    ]
    assert bridges_clear
    bond = np.array([0.0, 0.9, 2.0], dtype=float)
    bond /= np.linalg.norm(bond)
    assert abs(float(np.dot(bridges_clear[0].normal, bond))) < 1e-6
    assert float(bridges_clear[0].normal[2]) > 0.0


def test_ligand_bridge_porous_primary_and_slab_bottom_face():
    """Porous primary M-L bridges and bottom-face slab bridges are preserved."""
    cell_p = np.diag([12.0, 12.0, 12.0])
    sub_p = Atoms(
        "Zr2",
        positions=[[4.0, 6.0, 6.0], [6.5, 6.0, 6.0]],
        cell=cell_p,
        pbc=[True, True, True],
    )
    full_p = sub_p + Atoms(
        "O", positions=[[6.5, 6.0, 8.0]], cell=cell_p, pbc=[True, True, True]
    )
    p_bridges = [
        s
        for s in ligand_local_sites(sub_p, full_p, material_type="porous")
        if s.site_type == "bridge"
    ]
    assert any(1 in s.slab_indices and 2 in s.slab_indices for s in p_bridges)

    # Bottom-face slab ligand: normal points -z (outward from bottom face).
    cell_s = np.diag([10.0, 10.0, 20.0])
    sub_s = Atoms(
        "Ru2",
        positions=[[2.0, 5.0, 8.0], [7.0, 5.0, 8.0]],
        cell=cell_s,
        pbc=[True, True, False],
    )
    full_bot = sub_s + Atoms(
        "C", positions=[[2.9, 5.0, 6.0]], cell=cell_s, pbc=[True, True, False]
    )
    bot_bridges = [
        s
        for s in ligand_local_sites(sub_s, full_bot, material_type="slab")
        if s.site_type == "bridge"
    ]
    assert bot_bridges
    assert all(float(s.normal[2]) < 0.0 for s in bot_bridges)


def test_vertical_ml_bond_skips_buried_bridge_and_drop_near_catalog_pbc():
    """Strictly vertical M-L bonds skip bridges; drop_sites_near_catalog uses PBC."""
    cell = np.diag([8.0, 8.0, 16.0])
    substrate = Atoms(
        "Ru2",
        positions=[[0.15, 4.0, 5.0], [2.70, 4.0, 5.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    # Strictly vertical C directly above Ru0: |dot(bond_hat, +z)| == 1.0 > 0.98.
    full = substrate + Atoms(
        "C", positions=[[0.15, 4.0, 7.0]], cell=cell, pbc=substrate.get_pbc()
    )
    sites = ligand_local_sites(substrate, full, material_type="slab")
    assert any(s.site_type == "atop" for s in sites)
    assert not any(s.site_type == "bridge" and 0 in s.slab_indices for s in sites)

    # drop_sites_near_catalog drops periodic duplicates in O(N log N).
    pbc = np.array([True, True, False], dtype=bool)
    kept = drop_sites_near_catalog(sites + sites, [], cell=cell, pbc=pbc)
    assert len(kept) == len(sites)
    assert drop_sites_near_catalog(sites, sites, cell=cell, pbc=pbc) == []


def test_water_monolayer_discovers_bilayer_sites_and_places_second_layer():
    """Saturation mode discovers ligand_atop sites on a water monolayer for bilayer growth."""
    from ase.build import fcc111, molecule

    from metalsurfer.config import AdsorptionConfig
    from metalsurfer.placement.generators import (
        enumerate_placement_specs,
        generate_placements_from_specs,
    )
    from metalsurfer.placement.site_context import site_context_for_sampling
    from metalsurfer.placement.site_coords import periodic_accessibility_tree

    slab = fcc111("Pt", size=(3, 3, 3), vacuum=14.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    top_z = float(np.max(pos[:, 2]))
    top_idx = np.nonzero(pos[:, 2] > top_z - 0.5)[0]

    w0 = molecule("H2O")
    w0.translate(-w0.positions[0].copy())
    if w0.positions[1, 2] < 0.0:
        w0.rotate(180, "x")

    # Populate a dense first water monolayer (mixed flat + H-up) over all 9 Pt atoms.
    full_slab = slab.copy()
    for k, i in enumerate(top_idx):
        w = w0.copy()
        if k % 2 == 0:
            w.rotate(75, "x")
        w.translate(pos[i] + np.array([0.0, 0.0, 2.25]))
        full_slab += w

    n_sub = len(slab)
    layer1_max_z = float(np.max(full_slab.positions[n_sub:, 2]))
    cfg = AdsorptionConfig(num_placements=16, seed=42, n_jobs=1)

    ctx = site_context_for_sampling(
        slab, cfg, material_type="slab", full_slab=full_slab
    )
    lig_sites = [s for s in ctx.sites if any(idx >= n_sub for idx in s.slab_indices)]
    assert lig_sites, "Expected exposed ligand_atop sites on top of the water monolayer"
    assert all(float(s.normal[2]) > 0.3 for s in lig_sites)
    assert all(float(s.xyz[2]) > top_z + 1.5 for s in lig_sites)

    specs = enumerate_placement_specs(
        [w0], slab, cfg, "O", 16, seed=42, full_slab=full_slab, material_type="slab"
    )
    out = generate_placements_from_specs(
        specs,
        [w0],
        full_slab,
        cfg,
        material_type="slab",
        smiles="O",
        slab_for_sites=slab,
    )
    placed = [item[0] for item in out if item[0] is not None]
    assert len(placed) == 16

    layer1_tree = periodic_accessibility_tree(
        np.asarray(full_slab.positions[n_sub:], dtype=float),
        np.asarray(full_slab.get_cell(), dtype=float),
        np.array([True, True, False], dtype=bool),
        max_distance=8.0,
    )
    bilayer_poses = [
        (mol, desc)
        for mol, desc in placed
        if float(np.mean(mol.positions[:, 2])) > layer1_max_z
    ]
    assert len(bilayer_poses) >= 6, (
        f"Expected >= 6 second-layer water placements above z={layer1_max_z:.2f}, "
        f"got {len(bilayer_poses)}"
    )
    for mol, _desc in bilayer_poses:
        d_l1 = float(np.min(layer1_tree.query(mol.positions, k=1)[0]))
        assert 1.0 <= d_l1 <= 3.5, (
            f"Second-layer water not in physical contact with first layer (d={d_l1:.2f} Å)"
        )


def test_ligand_local_sites_preserves_symmetric_1x1_periodic_bridges():
    """A ligand bridging two periodic images of atom 0 on a 1x1 cell emits both bridges."""

    cell = np.diag([3.0, 3.0, 15.0])
    slab = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=[True, True, False])
    full = slab + Atoms("O", positions=[[1.5, 0.0, 1.6]])
    sites = ligand_local_sites(slab, full, material_type="slab")
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert len(bridges) == 2
    xs = sorted(round(float(b.xyz[0]), 2) for b in bridges)
    assert xs == [0.75, 2.25]

    # Bare-substrate void (pore) sites must not suppress exposed ligand wall sites.
    from metalsurfer.placement.site_types import Site

    void_site = Site(
        xyz=bridges[0].xyz.copy(),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="porous",
        site_source="voronoi",
        env_fingerprint=((), (), 0),
        kind="void",
    )
    kept = drop_sites_near_catalog(
        [bridges[0]],
        [void_site],
        cell=cell,
        pbc=np.array([True, True, True], dtype=bool),
    )
    assert len(kept) == 1


def test_site_context_for_sampling_filters_slab_ligand_sites_by_side_policy():
    from metalsurfer.config import AdsorptionConfig
    from metalsurfer.placement.site_context import site_context_for_sampling
    from tests.conftest import make_slab

    slab = make_slab(nx=2, ny=2, n_layers=2)
    z_min = float(np.min(slab.positions[:, 2]))
    full = slab + Atoms("O", positions=[[2.0, 2.0, z_min - 1.6]])
    ctx_pos = site_context_for_sampling(
        slab,
        AdsorptionConfig(side_policy="positive"),
        material_type="slab",
        full_slab=full,
    )
    assert ctx_pos.sites
    assert all(float(s.normal[2]) >= -1e-6 for s in ctx_pos.sites)
    ctx_all = site_context_for_sampling(
        slab,
        AdsorptionConfig(side_policy="all"),
        material_type="slab",
        full_slab=full,
    )
    assert len(ctx_pos.sites) < len(ctx_all.sites)
    assert any(float(s.normal[2]) < -0.5 for s in ctx_all.sites)
