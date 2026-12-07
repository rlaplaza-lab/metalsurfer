"""Shared topology-overlap smoke for wall-near site generators."""

import numpy as np
import pytest
from scipy.spatial import KDTree

from metalsurfer.placement.site_enumeration import get_unified_sites

from ..conftest import make_slab


@pytest.mark.parametrize(
    ("site_generator", "near_frac", "tight_frac", "size_floor"),
    [
        ("adaptive_grid", 0.60, 0.25, 4),
        ("rolling_probe", 0.50, None, 2),
    ],
)
def test_unified_sites_overlap_topology_on_slab(
    site_generator, near_frac, tight_frac, size_floor
):
    slab = make_slab(nx=3, ny=3, n_layers=3)
    grid = get_unified_sites(
        slab, material_type="slab", site_generator=site_generator, n_jobs=1
    )
    assert len(grid) > 0
    assert {s.site_source for s in grid} <= {site_generator}
    assert all(s.slab_indices and s.env_fingerprint for s in grid)
    assert all(s.clearance is not None for s in grid)
    assert all(s.tangent_basis is not None for s in grid)
    assert {s.site_type for s in grid} & {"hollow", "bridge", "atop"}
    base = get_unified_sites(slab, material_type="slab", site_generator="topology")
    assert max(len(base) // 8, size_floor) <= len(grid) <= max(4 * len(base), 250)
    grid_xyz = np.asarray([s.xyz for s in grid], dtype=float)
    base_xyz = np.asarray([s.xyz for s in base], dtype=float)
    dists, _ = KDTree(grid_xyz).query(base_xyz, k=1)
    assert float(np.mean(np.asarray(dists, dtype=float) <= 1.5)) >= near_frac
    if tight_frac is not None:
        assert float(np.mean(np.asarray(dists, dtype=float) <= 1.0)) >= tight_frac
        topo_hollows = [s for s in base if s.site_type == "hollow"]
        if topo_hollows:
            h_xyz = np.asarray([s.xyz for s in topo_hollows], dtype=float)
            h_dists, _ = KDTree(grid_xyz).query(h_xyz, k=1)
            assert float(np.mean(np.asarray(h_dists, dtype=float) <= 1.25)) >= 0.50
            assert any(len(s.slab_indices) >= 3 for s in grid)
