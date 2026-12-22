"""Unit tests for :class:`~metalsurfer.placement.site_types.Site`."""

from typing import Any

import numpy as np
import pytest

from metalsurfer.placement.site_types import (
    Site,
    site_kind_from_type_and_supports,
    with_symmetry,
)


def _site(**overrides: Any) -> Site:
    base: dict[str, Any] = dict(
        xyz=np.array([1.0, 2.0, 3.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(0,),
        site_source="voronoi",
        env_fingerprint=(),
    )
    base.update(overrides)
    return Site(**base, material_type="slab")


def test_site_xy_returns_copy() -> None:
    site = _site()
    xy = site.xy
    xy[0] = 99.0
    assert site.xyz[0] == pytest.approx(1.0)


def test_site_arrays_are_immutable() -> None:
    site = _site(tangent_basis=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert not site.xyz.flags.writeable
    assert not site.normal.flags.writeable
    assert site.tangent_basis is not None
    assert not site.tangent_basis.flags.writeable
    with pytest.raises(ValueError):
        site.xyz[0] = 5.0


def test_site_normal_is_unit_length() -> None:
    site = _site(normal=np.array([0.0, 0.0, 2.0]))
    np.testing.assert_allclose(site.normal, [0.0, 0.0, 1.0])
    assert float(np.linalg.norm(site.normal)) == pytest.approx(1.0)


def test_with_symmetry_preserves_geometry_fields() -> None:
    site = _site()
    enriched = with_symmetry(
        site, symmetry_multiplicity=3, symmetry_equivalent_sites=((0.0, 0.0, 1.0),)
    )
    np.testing.assert_array_equal(enriched.xyz, site.xyz)
    np.testing.assert_array_equal(enriched.normal, site.normal)
    assert enriched.site_type == site.site_type
    assert enriched.slab_indices == site.slab_indices
    assert enriched.material_type == site.material_type
    assert enriched.symmetry_multiplicity == 3
    assert enriched.symmetry_equivalent_sites == ((0.0, 0.0, 1.0),)


def test_site_kind_from_type_and_supports() -> None:
    assert site_kind_from_type_and_supports("hollow", (0, 1, 2)) == "wall"
    assert site_kind_from_type_and_supports("pore", ()) == "void"
    assert site_kind_from_type_and_supports("atop", ()) == "void"


def test_site_kind_auto_derives_wall_and_void():
    wall = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        slab_indices=(0, 1, 2),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("Ru",), (0,), 1),
    )
    assert wall.kind == "wall"

    pore = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="pore",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 0),
    )
    assert pore.kind == "void"

    empty_support = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="atop",
        slab_indices=(),
        material_type="slab",
        site_source="test",
        env_fingerprint=((), (), 1),
    )
    assert empty_support.kind == "void"


def test_site_kind_explicit_override():
    site = Site(
        xyz=np.array([0.0, 0.0, 5.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="hollow",
        slab_indices=(0, 1, 2),
        material_type="slab",
        site_source="test",
        env_fingerprint=(("Ru",), (0,), 1),
        kind="void",
    )
    assert site.kind == "void"
