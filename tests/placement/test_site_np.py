"""Regression tests for the shared nanoparticle topology helpers."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from metalsurfer.placement import get_unified_sites
from metalsurfer.placement.site_topology import try_delaunay


def test_try_delaunay_accepts_three_non_collinear_points():
    tri = try_delaunay(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]))
    assert tri is not None
    assert tri.simplices.shape == (1, 3)


@pytest.mark.parametrize(
    "points",
    [
        np.empty((0, 2), dtype=float),
        np.array([[0.0, 0.0], [1.0, 1.0]]),
    ],
)
def test_try_delaunay_returns_none_for_fewer_than_three_points(points):
    assert try_delaunay(points) is None


def test_try_delaunay_returns_none_for_collinear_points():
    assert try_delaunay(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])) is None


def _three_atom_top_layer_slab():
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    z = slab.get_positions()[:, 2]
    top = np.nonzero(np.isclose(z, np.max(z)))[0]
    assert len(top) == 4
    del slab[int(top[-1])]
    z = slab.get_positions()[:, 2]
    top = np.nonzero(np.isclose(z, np.max(z)))[0]
    assert len(top) == 3
    return slab


def test_get_unified_sites_three_atom_top_layer_has_bridge_and_hollow():
    sites = get_unified_sites(
        _three_atom_top_layer_slab(), material_type="slab", site_generator="topology"
    )
    sources = {s.site_source for s in sites}
    assert "topology_bridge" in sources
    assert "topology_hollow" in sources
    auto_sites = get_unified_sites(_three_atom_top_layer_slab(), material_type="slab")
    assert {"atop", "bridge", "hollow"} <= {s.site_type for s in auto_sites}


def test_nanoparticle_faceted_nanorod_preserves_hull_facet_normals() -> None:
    """Elongated nanorod side-wall sites use facet normals, not radial site - com."""
    a = 2.7
    coords = [
        [ix * a, iy * a, iz * a]
        for ix in range(2)
        for iy in range(2)
        for iz in range(6)
    ]
    rod = Atoms(
        ["Pt"] * len(coords),
        positions=coords,
        cell=[30.0, 30.0, 40.0],
        pbc=False,
    )
    rod.center()
    sites = get_unified_sites(
        rod, material_type="nanoparticle", site_generator="topology"
    )
    assert sites
    com = np.mean(rod.get_positions(), axis=0)
    # Side-wall 4-fold hollow near the top/bottom end of the rod: facet normal
    # lies strictly in the xy plane (|n_z| == 0), whereas site - com is tilted >60°.
    side_hollows = [
        s
        for s in sites
        if s.site_type == "hollow"
        and abs(float(s.xyz[2] - com[2])) > 3.5
        and max(abs(float(s.xyz[0] - com[0])), abs(float(s.xyz[1] - com[1]))) > 1.0
    ]
    assert side_hollows
    for s in side_hollows:
        assert abs(float(s.normal[2])) < 1e-6


def test_dimer_bridge_normal_perpendicular_and_yz_plane_canonical():
    """Dimer bridge normal is perpendicular to bond; YZ-plane cluster has canonical +x normal."""
    from metalsurfer.placement.site_topology import _fallback_cluster_normals

    dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    sites = get_unified_sites(dimer, material_type="nanoparticle")
    bridges = [s for s in sites if s.site_type == "bridge"]
    assert bridges
    bond_dir = np.array([1.0, 0.0, 0.0])
    for b in bridges:
        assert abs(float(np.dot(b.normal, bond_dir))) < 1e-6

    yz_tri = np.array([[0.0, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]])
    nrms = _fallback_cluster_normals(yz_tri)
    assert np.allclose(nrms, np.array([[1.0, 0.0, 0.0]] * 3))
