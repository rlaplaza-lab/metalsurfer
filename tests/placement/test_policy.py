"""Batch placement-spec builder policies."""

import itertools
import math

import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.models import PlacementSpec
from metalsurfer.placement import (
    enumerate_placement_specs,
    generate_placement_from_spec,
)
from metalsurfer.placement import (
    geometry as placement_geometry,
)
from metalsurfer.placement._constants import (
    _AZIMUTH,
    _AZIMUTH_IN_PLANE,
    _EARLY_CAP_WORKING_SET_MULTIPLIER,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
    _TILT_FULL,
    _WALL_Z_FRACTIONS,
    _Z_FRACTIONS,
)
from metalsurfer.placement.policy import (
    _TILT_PARALLEL,
    _flat_aromatic_parallel_total,
    _parallel_aip_values,
    _stratified_sample,
    _unravel_parallel_flat,
    build_batch_placement_specs,
    max_batch_placement_specs,
)

from ..conftest import (
    make_placement_spec,
    make_slab,
)
from ._helpers import (
    TEST_SEED,
    _site_type_atop,
)


def _build_specs(**overrides: object) -> list[PlacementSpec]:
    """Build placement specs with compact defaults for policy tests."""
    params: dict[str, object] = {
        "n_conformers": 1,
        "site_indices": [0],
        "site_type_for_index": _site_type_atop,
        "shape": "round",
        "n_binders": 1,
        "flat_aromatic": False,
        "parallel_fraction": 0.0,
        "n_desired": 10**6,
        "seed": TEST_SEED,
    }
    params.update(overrides)
    return build_batch_placement_specs(**params)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "n_conformers,site_indices,shape,n_binders,flat_aromatic",
    [
        (2, [0, 1, 2], "round", 1, False),
        (1, [0, 1], "flat", 2, True),
    ],
)
def test_max_batch_specs_matches_build_batch_uncapped(
    n_conformers, site_indices, shape, n_binders, flat_aromatic
):
    expected = max_batch_placement_specs(
        n_conformers=n_conformers,
        site_indices=site_indices,
        n_binders=n_binders,
        flat_aromatic=flat_aromatic,
        site_type_for_index=_site_type_atop,
    )
    actual = _build_specs(
        n_conformers=n_conformers,
        site_indices=site_indices,
        shape=shape,
        n_binders=n_binders,
        flat_aromatic=flat_aromatic,
        parallel_fraction=0.5,
        n_desired=10**7,
    )
    assert len(actual) == expected


def test_build_batch_specs_tilt_zero_drops_redundant_azimuth_in_plane():
    """At tilt=0, azimuth_in_plane is fixed to 0 (azimuth already covers in-plane)."""
    specs = _build_specs(
        shape="flat",
        flat_aromatic=True,
        parallel_fraction=1.0,
        n_desired=10**7,
    )
    tilt0 = [s for s in specs if s.orientation_type == "parallel" and s.tilt_deg == 0.0]
    assert tilt0
    assert all(s.azimuth_in_plane_deg == 0.0 for s in tilt0)
    # Nonzero tilt still varies azimuth_in_plane.
    tilted = [
        s for s in specs if s.orientation_type == "parallel" and s.tilt_deg != 0.0
    ]
    assert tilted
    assert {s.azimuth_in_plane_deg for s in tilted} > {0.0}


def test_tilt_zero_azimuth_pairs_collapse_to_eight_geometries():
    """At tilt=0, az × aip commute about the normal → 8 unique of 32 pairs."""
    pos = np.array(
        [
            [1.3, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [-0.5, 0.866, 0.0],
            [-1.0, 0.0, 0.0],
            [-0.5, -0.866, 0.0],
            [0.5, -0.866, 0.0],
        ],
        dtype=float,
    )
    normal = np.array([0.0, 0.0, 1.0])
    unique: set[bytes] = set()
    for az in _AZIMUTH:
        for aip in _AZIMUTH_IN_PLANE:
            base, _R_base = placement_geometry._flat_orientation_from_principal_axis(
                pos, normal, azimuth_in_plane_deg=aip
            )
            rotated, _R_tilt = placement_geometry._rotation_with_tilt(
                base, normal, 0.0, az
            )
            rounded = np.round(rotated, decimals=6)
            # Canonicalize +0.0/-0.0 so tobytes() uniqueness matches geometry uniqueness.
            rounded[rounded == 0.0] = 0.0
            unique.add(rounded.tobytes())
    assert len(unique) == len(_AZIMUTH)
    assert len(unique) < len(_AZIMUTH) * len(_AZIMUTH_IN_PLANE)


def test_build_batch_specs_respects_n_desired():
    n_desired = 7
    specs = _build_specs(
        n_conformers=3,
        site_indices=[0, 1, 2],
        parallel_fraction=0.5,
        n_desired=n_desired,
    )
    assert len(specs) == n_desired


def test_build_batch_specs_dissociative_branch_capacity_and_sampling():
    """Dissociative batch policy covers non-empty, zero-pair, capacity, and beyond-prefix sampling."""
    base_kw = dict(
        site_type_for_index=lambda _idx: "hollow",
        shape="linear",
        n_binders=0,
        dissociative=True,
    )
    specs = _build_specs(n_conformers=2, n_desired=100, n_hollow_pairs=3, **base_kw)
    assert specs and all(s.orientation_type == "dissociative" for s in specs)
    assert all(0 <= s.site_index < 3 for s in specs)

    assert _build_specs(n_desired=10, n_hollow_pairs=0, **base_kw) == []
    assert (
        max_batch_placement_specs(
            n_conformers=1,
            site_indices=[0],
            n_binders=0,
            flat_aromatic=False,
            dissociative=True,
            n_hollow_pairs=0,
        )
        == 0
    )
    assert max_batch_placement_specs(
        n_conformers=1,
        site_indices=[0],
        n_binders=0,
        flat_aromatic=False,
        dissociative=True,
        n_hollow_pairs=4,
    ) == 4 * len(_WALL_Z_FRACTIONS)

    # Early-cap samples beyond prefix pair indices after z expansion.
    wide = _build_specs(n_desired=40, n_hollow_pairs=200, **base_kw)
    indices = {s.site_index for s in wide}
    assert len(wide) == 40 and max(indices) >= 32 and len(indices) > 1


def test_short_draw_cycles_wall_height_shells():
    """A short batch includes contact, halfway, and van der Waals starts."""
    specs = _build_specs(n_desired=3)
    assert [float(spec.z_fraction) for spec in specs[:3]] == list(_WALL_Z_FRACTIONS)


def test_wall_near_grid_collapses_contact_z_fractions():
    """Wall-near z < 0.5 repeats the contact COM; pores keep every fraction."""
    wall = _build_specs()
    wall_z = {float(s.z_fraction) for s in wall}
    assert wall_z
    assert wall_z <= {0.5, 0.7, 0.9}
    assert 0.5 in wall_z

    pores = _build_specs(site_type_for_index=lambda _index: "pore")
    pore_z = {float(s.z_fraction) for s in pores}
    assert pore_z == set(_Z_FRACTIONS)


def test_mixed_catalog_keeps_each_sites_height_axis():
    """A void site keeps every shell; a wall site keeps contact and above."""
    specs = _build_specs(
        site_indices=[0, 1],
        site_type_for_index=lambda index: "pore" if index == 0 else "atop",
        site_is_void_for_index=lambda index: index == 0,
    )
    by_site: dict[int, set[float]] = {}
    for spec in specs:
        by_site.setdefault(int(spec.site_index), set()).add(float(spec.z_fraction))
    assert by_site[0] == set(_Z_FRACTIONS)
    assert by_site[1] == set(_WALL_Z_FRACTIONS)


@pytest.mark.parametrize(
    "parallel_fraction,n_desired,expect_only",
    [
        (0.0, 8, "EN-down"),
        (1.0, 8, "parallel"),
        (0.0, 1, "EN-down"),
        (1.0, 1, "parallel"),
    ],
)
def test_build_batch_specs_flat_aromatic_honors_parallel_fraction(
    parallel_fraction, n_desired, expect_only
):
    specs = _build_specs(
        shape="flat",
        n_binders=2,
        flat_aromatic=True,
        parallel_fraction=parallel_fraction,
        n_desired=n_desired,
    )
    assert len(specs) == n_desired
    assert {s.orientation_type for s in specs} == {expect_only}


def test_occupancy_counts_are_equal_and_keep_site_type():
    """Counts alternate. A high count does not lead, and site_type stays natural."""

    def _bin(site_idx: int) -> str:
        return "2" if int(site_idx) in {1, 3} else "0"

    specs = _build_specs(
        site_indices=[0, 1, 2, 3],
        n_desired=8,
        site_bin_for_index=_bin,
    )
    assert len(specs) == 8
    assert {spec.site_type for spec in specs} == {"atop"}
    counts = [_bin(spec.site_index) for spec in specs]
    assert counts == ["0", "2"] * 4


def test_same_count_does_not_hide_atops_behind_bridges():
    """Bridges and vacant atops that share a count both appear in a short draw."""
    specs = _build_specs(
        site_indices=[0, 1, 2, 3, 4],
        site_type_for_index=lambda site_idx: "bridge" if int(site_idx) < 3 else "atop",
        n_desired=8,
        site_bin_for_index=lambda _site: "1",
    )
    assert len(specs) == 8
    assert "atop" in {spec.site_type for spec in specs[:4]}
    assert "bridge" in {spec.site_type for spec in specs}


def test_many_counts_still_open_on_a_contact_pose():
    """A draw the size of the count list is one contact pose per count.

    Each count holds every binding mode. The opening type rotates, so the
    draw is not one mode repeated.
    """
    modes = ("atop", "bridge", "hollow")
    n_counts = len(modes)
    per_count = len(modes)

    def _bin(site_idx: int) -> str:
        return str(int(site_idx) // per_count)

    specs = _build_specs(
        site_indices=list(range(n_counts * per_count)),
        site_type_for_index=lambda site_idx: modes[int(site_idx) % len(modes)],
        n_desired=n_counts,
        site_bin_for_index=_bin,
    )
    assert len(specs) == n_counts
    assert {_bin(spec.site_index) for spec in specs} == {
        str(i) for i in range(n_counts)
    }
    assert {spec.site_type for spec in specs} == set(modes)
    assert {float(spec.z_fraction) for spec in specs} == {float(_WALL_Z_FRACTIONS[0])}
    assert {float(spec.tilt_deg) for spec in specs} == {0.0}


def _coverage_type(site_idx: int) -> str:
    return ("atop", "hollow", "bridge")[int(site_idx)]


def _coverage_clearance(site_idx: int) -> float:
    """Hollow is strictly clearer than atop. The bridge clearance is not finite."""
    window = float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM)
    if int(site_idx) == 1:
        return window + window
    if int(site_idx) == 2:
        return float("inf")
    return 0.0


@pytest.mark.parametrize(
    ("parallel_fraction", "shape", "flat_aromatic", "n_binders"),
    [(0.0, "round", False, 1), (1.0, "flat", True, 2)],
)
def test_same_count_reserves_each_finite_site_type(
    parallel_fraction: float,
    shape: str,
    flat_aromatic: bool,
    n_binders: int,
):
    """One count's contact shell keeps every finite binding mode.

    The draw is the wall shells of the opening type, then the other finite
    contact. A non-finite clearance is not a substrate site.
    """
    contact = float(_WALL_Z_FRACTIONS[0])
    n_desired = len(_WALL_Z_FRACTIONS) + 1
    specs = _build_specs(
        site_indices=[0, 1, 2],
        site_type_for_index=_coverage_type,
        shape=shape,
        n_binders=n_binders,
        flat_aromatic=flat_aromatic,
        parallel_fraction=parallel_fraction,
        n_desired=n_desired,
        site_bin_for_index=lambda _site: "0",
        site_clearance_for_index=_coverage_clearance,
        site_is_ligand_for_index=lambda idx: int(idx) == 2,
    )
    assert len(specs) == n_desired
    assert specs[0].site_type == "atop"
    assert float(specs[0].z_fraction) == contact
    assert float(specs[0].tilt_deg) == 0.0
    contacts = {
        spec.site_type
        for spec in specs
        if float(spec.z_fraction) == contact and float(spec.tilt_deg) == 0.0
    }
    assert contacts == {"atop", "hollow"}
    assert all(spec.site_index != 2 for spec in specs)


def test_en_down_coverage_uses_the_clearer_site():
    """Flat aromatic EN-down keeps the clearer site of an occupancy count."""
    specs = _build_specs(
        site_indices=[0, 1],
        shape="flat",
        n_binders=2,
        flat_aromatic=True,
        n_desired=4,
        site_bin_for_index=lambda site_idx: "0" if int(site_idx) == 1 else "3",
        site_clearance_for_index=lambda site_idx: 4.0 if int(site_idx) == 1 else 0.2,
    )
    en_down = [spec for spec in specs if spec.orientation_type == "EN-down"]
    assert en_down
    assert any(spec.site_index == 1 for spec in en_down)
    clearer = [spec for spec in en_down if spec.site_index == 1]
    assert float(clearer[0].z_fraction) == 0.5
    assert float(clearer[0].tilt_deg) == 0.0


def test_rare_occupancy_count_survives_large_catalog_cap():
    """A single positive-count site stays in the draw without occupying the front."""
    specs = _build_specs(
        site_indices=list(range(900)),
        n_desired=40,
        site_bin_for_index=lambda site_idx: "1" if int(site_idx) == 777 else "0",
    )
    assert len(specs) == 40
    assert any(int(spec.site_index) == 777 for spec in specs)
    assert specs[0].site_index != 777


def test_build_batch_specs_flat_aromatic_large_grid_capped():
    n_desired = 20
    specs = _build_specs(
        site_indices=list(range(50)),
        shape="flat",
        n_binders=2,
        flat_aromatic=True,
        parallel_fraction=0.5,
        n_desired=n_desired,
    )
    assert len(specs) == n_desired
    n_par = sum(1 for s in specs if s.orientation_type == "parallel")
    n_en = sum(1 for s in specs if s.orientation_type == "EN-down")
    assert n_par == 10
    assert n_en == 10
    assert len({s.placement_index for s in specs}) == n_desired


def test_build_batch_specs_tops_up_when_one_branch_filtered():
    """If filter empties one orientation branch, fill n_desired from the other."""
    n_desired = 20
    specs = _build_specs(
        site_indices=list(range(50)),
        shape="flat",
        n_binders=2,
        flat_aromatic=True,
        parallel_fraction=0.5,
        n_desired=n_desired,
        filter_spec=lambda s: s.orientation_type != "parallel",
    )
    assert len(specs) == n_desired
    assert {s.orientation_type for s in specs} == {"EN-down"}


def test_flat_aromatic_binder_count_scales_en_down_capacity():
    """Charged atoms raise n_binders, so the EN-down capacity grows."""
    n_conformers, n_sites = 1, 2
    base = max_batch_placement_specs(
        n_conformers=n_conformers,
        site_indices=list(range(n_sites)),
        n_binders=1,
        flat_aromatic=True,
        site_type_for_index=_site_type_atop,
    )
    with_charge = max_batch_placement_specs(
        n_conformers=n_conformers,
        site_indices=list(range(n_sites)),
        n_binders=2,
        flat_aromatic=True,
        site_type_for_index=_site_type_atop,
    )
    assert with_charge > base
    # The EN-down axis grows linearly with the binder count while the
    # parallel axis is binder-independent: the delta is one binder block.
    z_total = n_sites * 3  # wall sites keep z_fraction >= 0.5 (3 of 5 values)
    en_delta = n_conformers * len(_TILT_FULL) * len(_AZIMUTH) * z_total
    assert with_charge - base == en_delta


def test_build_batch_specs_filter_spec_reduces_count():
    all_specs = _build_specs(
        n_conformers=2,
        site_indices=[0, 1],
        parallel_fraction=0.5,
        n_desired=10**7,
    )
    filtered_specs = _build_specs(
        n_conformers=2,
        site_indices=[0, 1],
        parallel_fraction=0.5,
        n_desired=10**7,
        filter_spec=lambda s: s.tilt_deg == 0.0,
    )
    assert len(filtered_specs) < len(all_specs)
    assert all(s.tilt_deg == 0.0 for s in filtered_specs)


def test_build_batch_specs_placement_indices_are_unique():
    specs = _build_specs(
        n_conformers=2,
        site_indices=[0, 1, 2],
        parallel_fraction=0.5,
        n_desired=50,
    )
    ids = [s.placement_index for s in specs]
    assert len(set(ids)) == len(ids), "placement_index values must be unique"


def test_policy_subsample_covers_multiple_site_types():
    site_types = {0: "atop", 1: "bridge", 2: "hollow"}
    specs = _build_specs(
        site_indices=[0, 1, 2],
        site_type_for_index=site_types.get,
        parallel_fraction=0.5,
        n_desired=24,
        seed=0,
    )
    types = {s.site_type for s in specs}
    assert len(types) >= 2


@pytest.mark.parametrize("flat_aromatic", [False, True])
def test_policy_stratified_is_seed_deterministic(flat_aromatic):
    kwargs = dict(
        n_conformers=2 if flat_aromatic else 1,
        site_indices=[0, 1, 2],
        site_type_for_index=lambda i: ["atop", "bridge", "hollow"][i],
        shape="flat" if flat_aromatic else "round",
        n_binders=2 if flat_aromatic else 1,
        flat_aromatic=flat_aromatic,
        parallel_fraction=0.5,
        n_desired=24 if flat_aromatic else 18,
        seed=7,
    )
    a = _build_specs(**kwargs)
    b = _build_specs(**kwargs)

    def _key(s: PlacementSpec) -> tuple:
        return (
            s.conformer_index,
            s.orientation_type,
            s.face_flip,
            s.en_atom_index,
            s.site_index,
            s.tilt_deg,
            s.azimuth_deg,
            s.azimuth_in_plane_deg,
            s.z_fraction,
        )

    assert len(a) == len(b) == kwargs["n_desired"]
    assert [_key(s) for s in a] == [_key(s) for s in b]


def test_cco_generation_yield_meets_seeded_bar():
    """Flexible ethanol should clear the seeded 90% generation bar."""

    slab = make_slab()
    n_desired = 30
    config = AdsorptionConfig(
        num_conformers=5,
        num_placements=n_desired,
        seed=42,
        slab_relaxation_mode="none",
        device="cpu",
    )
    result = create_conformers_from_smiles("CCO", config=config)
    assert result is not None
    conformers, _ = result
    specs = enumerate_placement_specs(
        conformers,
        slab,
        config,
        "CCO",
        n_desired=n_desired,
        seed=42,
        material_type="slab",
    )
    n_ok = 0
    for spec in specs:
        placed = generate_placement_from_spec(
            spec, conformers, slab, config, smiles="CCO", material_type="slab"
        )
        if placed is not None:
            n_ok += 1
    min_ok = max(27, int(math.ceil(0.9 * n_desired)))
    assert n_ok >= min_ok, (
        f"CCO generation yield too low: {n_ok}/{n_desired} (need >= {min_ok})"
    )


def test_build_batch_specs_else_branch_early_caps_without_prefix_bias():
    """Non-flat path must not materialize the full Cartesian grid before subsample."""
    n_sites = 1000
    n_conformers = 3
    n_desired = 20
    site_indices = list(range(n_sites))
    full_grid = (
        n_conformers * len(_TILT_FULL) * len(_AZIMUTH) * len(_Z_FRACTIONS) * n_sites
    )
    assert full_grid > 100_000

    specs = _build_specs(
        n_conformers=n_conformers,
        site_indices=site_indices,
        parallel_fraction=0.5,
        n_desired=n_desired,
    )
    assert len(specs) == n_desired

    # Uniform sample of the working set must not collapse to the product prefix
    # (tilt=0, az=0, z=first, sites 0..n).
    az_vals = {s.azimuth_deg for s in specs}
    tilt_vals = {s.tilt_deg for s in specs}
    conf_vals = {s.conformer_index for s in specs}
    site_vals = {s.site_index for s in specs}
    assert len(az_vals) > 1
    assert len(tilt_vals) > 1
    assert len(conf_vals) >= 2
    # Sites should not be only the first working_cap / n_pose contiguous block.
    assert max(site_vals) > n_desired * _EARLY_CAP_WORKING_SET_MULTIPLIER


def test_single_site_type_short_draw_follows_phased_diagonal():
    """One site type: first height cycle is the mild-tilt diagonal of shell ``p``."""
    conformers = (0, 1, 2, 3)
    sites = (0, 1, 2, 3)
    pool = [
        make_placement_spec(
            0,
            conformer_index=ci,
            site_index=site,
            site_type=None,
            tilt_deg=tilt,
            azimuth_deg=az,
            z_fraction=zf,
        )
        for zf, tilt, ci, az, site in itertools.product(
            _Z_FRACTIONS, (0.0, 45.0), conformers, _AZIMUTH, sites
        )
    ]

    selected = _stratified_sample(pool, n_desired=10, seed=0)
    assert len(selected) == 10
    n_z = len(_Z_FRACTIONS)
    first, second = selected[:n_z], selected[n_z:]
    assert [s.z_fraction for s in first] == sorted(
        _Z_FRACTIONS, key=lambda z: (abs(z - 0.5), z)
    )
    assert all(s.tilt_deg == 0.0 for s in first)
    for phase, spec in enumerate(first):
        assert spec.conformer_index == conformers[phase % len(conformers)]
        assert spec.azimuth_deg == pytest.approx(_AZIMUTH[phase % len(_AZIMUTH)])
        assert spec.site_index == sites[phase % len(sites)]
    first_keys = {(s.conformer_index, s.azimuth_deg, s.site_index) for s in first}
    second_keys = {(s.conformer_index, s.azimuth_deg, s.site_index) for s in second}
    assert first_keys.isdisjoint(second_keys)
    assert all(s.tilt_deg == 0.0 for s in second)
    contact_z = _Z_FRACTIONS[0]
    contact = [spec for spec in selected if spec.z_fraction == contact_z]
    assert len(contact) >= 2
    assert contact[1].site_index != contact[0].site_index
    assert contact[1].conformer_index == contact[0].conformer_index


def _draw_covering_grid(*, n_conformers: int, n_sites: int, n_z: int) -> int:
    """Smallest draw whose working set is the full kept-height product."""
    n_total = n_conformers * len(_TILT_FULL) * len(_AZIMUTH) * n_z * n_sites
    return (
        n_total + _EARLY_CAP_WORKING_SET_MULTIPLIER - 1
    ) // _EARLY_CAP_WORKING_SET_MULTIPLIER


def _span_draw(
    site_indices: list[int], site_type, **overrides: object
) -> list[PlacementSpec]:
    n_z = (
        len(_Z_FRACTIONS)
        if overrides.get("site_is_void_for_index")
        else len(_WALL_Z_FRACTIONS)
    )
    return _build_specs(
        site_indices=site_indices,
        site_type_for_index=site_type,
        n_desired=_draw_covering_grid(
            n_conformers=1, n_sites=len(site_indices), n_z=n_z
        ),
        **overrides,
    )


def test_wall_short_draw_follows_span_order():
    """Wall heights open on the spanned sites, not the lowest numeric ids."""
    site_indices = [10, 0, 3]
    prefix = _span_draw(site_indices, _site_type_atop)[: len(_WALL_Z_FRACTIONS)]
    assert [s.site_index for s in prefix] == site_indices
    assert [float(s.z_fraction) for s in prefix] == list(_WALL_Z_FRACTIONS)
    assert all(s.tilt_deg == 0.0 for s in prefix)


def test_mixed_site_types_open_on_span_first_site():
    """Each site type leads with its span-first site before a later numeric id."""
    specs = _span_draw([10, 0, 7], lambda idx: "bridge" if idx == 7 else "hollow")
    hollow = [s.site_index for s in specs if s.site_type == "hollow"]
    bridge = [s.site_index for s in specs if s.site_type == "bridge"]
    assert hollow[:2] == [10, 0]
    assert bridge[0] == 7


def test_porous_short_draw_follows_span_order():
    """Pore round-robin leads with the spanned site, not the lowest id."""
    site_indices = [10, 0, 3]
    specs = _span_draw(
        site_indices,
        lambda _idx: "pore",
        round_robin_sites=True,
        site_is_void_for_index=lambda _idx: True,
    )
    n_z = len(_Z_FRACTIONS)
    assert [s.site_index for s in specs[:n_z]] == [site_indices[0]] * n_z
    assert specs[0].z_fraction == pytest.approx(0.5)
    assert specs[n_z].site_index == site_indices[1]


def test_flat_aromatic_large_grid_samples_beyond_prefix():
    """A flat-aromatic cap must not be conformer 0 and the first site indices."""
    n_desired = 12
    specs = _build_specs(
        n_conformers=6,
        site_indices=list(range(400)),
        shape="flat",
        n_binders=2,
        flat_aromatic=True,
        parallel_fraction=0.5,
        n_desired=n_desired,
    )
    assert len(specs) == n_desired
    assert len({s.conformer_index for s in specs}) > 1
    assert (
        max(s.site_index for s in specs) > n_desired * _EARLY_CAP_WORKING_SET_MULTIPLIER
    )


def test_policy_prior_prefers_mild_tilt_and_mid_z():
    """When subsampling, prefer milder tilts / mid z vs a uniform shuffle of the same pool."""
    # Build a synthetic pool dominated by extreme tilts/low z so priors matter.
    pool = [
        make_placement_spec(
            0,
            site_index=site_i,
            site_type=site_type,
            tilt_deg=tilt,
            z_fraction=zf,
        )
        for site_i, site_type in enumerate(["atop", "bridge", "hollow"])
        for tilt in (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
        for zf in (0.1, 0.3, 0.5, 0.7, 0.9)
    ]
    selected = _stratified_sample(pool, n_desired=18, seed=0)
    assert len(selected) == 18
    assert len({s.site_type for s in selected}) >= 2
    mean_tilt = float(np.mean([s.tilt_deg for s in selected]))
    assert mean_tilt < 40.0, f"mean tilt {mean_tilt:.4f} is not below the 40° grid mean"
    assert {round(s.z_fraction, 1) for s in selected} == {0.1, 0.3, 0.5, 0.7, 0.9}


def test_parallel_flat_unravel_matches_product_order():
    """Indexed parallel decode matches itertools.product × aip nesting."""
    n_conf = 2
    # Span order: wall shells on site 0, then the void shells on site 3.
    pairs = [
        (0, 0.5),
        (0, 0.7),
        (0, 0.9),
        (3, 0.1),
        (3, 0.3),
        (3, 0.5),
        (3, 0.7),
        (3, 0.9),
    ]

    def product_unweighted():
        for ci, ff, tl, azv, (si, zfv) in itertools.product(
            range(n_conf),
            [False, True],
            _TILT_PARALLEL,
            _AZIMUTH,
            pairs,
        ):
            for aip in _parallel_aip_values(tl):
                yield (
                    ci,
                    ff,
                    float(tl),
                    float(azv),
                    float(zfv),
                    float(aip),
                    si,
                )

    def product_weighted():
        for ff, tl, azv, (si, zfv), ci in itertools.product(
            [False, True],
            _TILT_PARALLEL,
            _AZIMUTH,
            pairs,
            range(n_conf),
        ):
            for aip in _parallel_aip_values(tl):
                yield (
                    ci,
                    ff,
                    float(tl),
                    float(azv),
                    float(zfv),
                    float(aip),
                    si,
                )

    n = _flat_aromatic_parallel_total(n_conformers=n_conf, n_site_z=len(pairs))
    unweighted = list(product_unweighted())
    weighted = list(product_weighted())
    assert len(unweighted) == n == len(weighted)
    for flat, expected in enumerate(unweighted):
        assert (
            _unravel_parallel_flat(
                flat,
                n_conformers=n_conf,
                site_z_pairs=pairs,
                conformer_fastest=False,
            )
            == expected
        )
    for flat, expected in enumerate(weighted):
        assert (
            _unravel_parallel_flat(
                flat,
                n_conformers=n_conf,
                site_z_pairs=pairs,
                conformer_fastest=True,
            )
            == expected
        )


def test_inf_clearance_substrate_site_ranks_ahead_of_finite():
    """Far-side unobstructed substrate sites (+inf clearance) rank first, not dropped."""
    same_type = _build_specs(
        site_indices=[0, 1, 2],
        site_type_for_index=lambda _i: "hollow",
        n_desired=3,
        site_bin_for_index=lambda _site: "0",
        site_clearance_for_index=lambda idx: (
            float("inf") if int(idx) == 2 else float(idx)
        ),
        site_is_ligand_for_index=lambda _idx: False,
    )
    assert same_type and same_type[0].site_index == 2

    multi_type = _build_specs(
        site_indices=[0, 1, 2],
        site_type_for_index=_coverage_type,
        n_desired=len(_WALL_Z_FRACTIONS) + 1,
        site_bin_for_index=lambda _site: "0",
        site_clearance_for_index=_coverage_clearance,
        site_is_ligand_for_index=lambda _idx: False,
    )
    assert any(spec.site_index == 2 for spec in multi_type)


def test_covered_non_flat_aromatic_respects_boltzmann_conformer_weights():
    """Boltzmann weights prioritize the lowest-energy conformer on covered round adsorbates."""
    specs = _build_specs(
        n_conformers=3,
        site_indices=list(range(6)),
        site_type_for_index=lambda _i: "hollow",
        n_desired=6,
        site_bin_for_index=lambda i: "0" if i < 3 else "1",
        site_clearance_for_index=lambda _i: 2.0,
        site_is_ligand_for_index=lambda _i: False,
        conformer_energies=[1.0, 0.0, 1.0],
        conformer_weighting="boltzmann",
        boltzmann_temperature=300.0,
    )
    assert specs
    assert all(spec.conformer_index == 1 for spec in specs)


def test_porous_wall_buckets_rotate_sites_across_heights():
    """With round_robin_sites=True, void buckets stay on site 0 across z while wall buckets rotate sites."""
    specs = _span_draw(
        [0, 1, 2, 3, 4],
        lambda idx: "pore" if idx < 2 else "atop",
        preferred_site_types=("pore",),
        round_robin_sites=True,
        site_is_void_for_index=lambda idx: idx < 2,
    )
    pore_sites = [s.site_index for s in specs if s.site_type == "pore"]
    atop_sites = [s.site_index for s in specs if s.site_type == "atop"]
    assert pore_sites[: len(_Z_FRACTIONS)] == [0] * len(_Z_FRACTIONS)
    assert atop_sites[: len(_WALL_Z_FRACTIONS)] == [2, 3, 4]

    # Single site type with mixed substrate + ligand sites still puts substrate first
    # via recursive ligand_sites forwarding, and mixed void+wall bucket uses wall order.
    from metalsurfer.placement.policy import _phased_axis_order

    sub_spec = make_placement_spec(0, site_index=0, site_type="atop")
    lig_spec = make_placement_spec(1, site_index=1, site_type="atop")
    ordered = _phased_axis_order(
        [(lig_spec, 0.0, ("atop", 1)), (sub_spec, 1.0, ("atop", 0))],
        phase=1,
        ligand_sites=frozenset({1}),
    )
    assert ordered[0].site_index == 0

    mixed_bucket = [
        make_placement_spec(i, site_index=s, site_type="0", z_fraction=zf)
        for i, (s, zf) in enumerate([(0, 0.5), (0, 0.7), (1, 0.5), (1, 0.7)])
    ]
    picked = _stratified_sample(
        mixed_bucket,
        n_desired=2,
        seed=0,
        round_robin_sites=True,
        void_sites=frozenset({0}),
    )
    # Mixed bucket (not pure void) must rotate sites across z rather than repeating site 0.
    assert len({s.site_index for s in picked}) == 2


def test_bare_catalog_covers_all_unique_sites_before_repeating():
    """On a 4-site fcc(111)/hcp(0001) slab (atop, bridge, fcc, hcp), n>=4 visits all 4."""
    site_types = {0: "atop", 1: "bridge", 2: "hollow", 3: "hollow"}
    specs_5 = _build_specs(
        site_indices=[0, 1, 2, 3],
        site_type_for_index=lambda i: site_types[i],
        shape="flat",
        n_binders=0,
        parallel_fraction=0.8,
        n_desired=5,
        seed=42,
    )
    assert len(specs_5) == 5
    # First 4 placements must cover every unique site (including both hollow orbits).
    assert {s.site_index for s in specs_5[:4]} == {0, 1, 2, 3}
    assert {s.site_index for s in specs_5} == {0, 1, 2, 3}

    specs_16 = _build_specs(
        site_indices=[0, 1, 2, 3],
        site_type_for_index=lambda i: site_types[i],
        shape="flat",
        n_binders=0,
        parallel_fraction=0.8,
        n_desired=16,
        seed=42,
    )
    assert len(specs_16) == 16
    # Every unique site gets multiple placements across a 16-pose draw.
    for site_idx in (0, 1, 2, 3):
        assert sum(1 for s in specs_16 if s.site_index == site_idx) >= 3


def test_policy_small_pool_bounded_stream_flats_and_inf_ligand_key():
    from metalsurfer.placement.policy import _bundle_sort_key

    assert _bundle_sort_key((True, float("inf"), [1])) < _bundle_sort_key(
        (True, 2.0, [0])
    )

    specs = [
        make_placement_spec(
            0, orientation_type="flat", site_index=0, site_type="atop", z_fraction=0.0
        ),
        make_placement_spec(
            1, orientation_type="flat", site_index=0, site_type="atop", z_fraction=1.0
        ),
        make_placement_spec(
            2, orientation_type="flat", site_index=1, site_type="bridge", z_fraction=0.5
        ),
        make_placement_spec(
            3, orientation_type="flat", site_index=2, site_type="hollow", z_fraction=0.5
        ),
    ]
    out = _stratified_sample(
        specs, 10, seed=0, preferred_site_types=("hollow",), round_robin_sites=True
    )
    assert len(out) == 4 and out[0].site_type == "hollow"

    built = _build_specs(
        n_conformers=3,
        site_indices=list(range(300)),
        parallel_fraction=0.5,
        n_desired=20,
        seed=42,
        filter_spec=lambda s: s.site_index % 2 == 0,
    )
    assert len(built) == 20 and all(s.site_index % 2 == 0 for s in built)

    # Zero conformers with flat_aromatic=True must return [] instead of ZeroDivisionError.
    assert (
        _build_specs(
            n_conformers=0,
            site_indices=[0, 1],
            shape="flat",
            flat_aromatic=True,
            parallel_fraction=0.5,
            n_desired=5,
            seed=0,
        )
        == []
    )


def test_boltzmann_working_set_preserves_dominant_conformer_under_cap():
    """With many conformers and a sharp Boltzmann prior, working-set cap must not starve conformer 0."""
    energies = [0.0] + [1.5] * 24  # ~1.0 Boltzmann weight on conformer 0
    specs = _build_specs(
        n_conformers=len(energies),
        site_indices=list(range(20)),
        parallel_fraction=0.5,
        n_desired=20,
        seed=7,
        conformer_energies=energies,
        conformer_weighting="boltzmann",
    )
    assert len(specs) == 20
    assert all(s.conformer_index == 0 for s in specs)


def test_dedupe_same_height_specs_collapses_wall_contact_preserves_void_and_dissoc():
    """Wall z_fraction <= 0.5 collapses to closest-to-0.5; >0.5, void/pore, dissoc stay distinct."""
    from metalsurfer.placement.spec_height_policy import (
        _dedupe_same_height_specs,
        _same_height_key,
    )

    wall_specs = [
        make_placement_spec(0, site_index=0, site_type="atop", z_fraction=0.1),
        make_placement_spec(1, site_index=0, site_type="atop", z_fraction=0.5),
        make_placement_spec(2, site_index=0, site_type="atop", z_fraction=0.3),
        make_placement_spec(3, site_index=0, site_type="atop", z_fraction=0.7),
        make_placement_spec(4, site_index=0, site_type="atop", z_fraction=0.9),
    ]
    assert _same_height_key(wall_specs[0]) == _same_height_key(wall_specs[1])
    assert _same_height_key(wall_specs[1]) != _same_height_key(wall_specs[3])
    deduped = _dedupe_same_height_specs(wall_specs)
    assert [s.z_fraction for s in deduped] == [0.5, 0.7, 0.9]
    # Without 0.5 present, closest to 0.5 (0.3 over 0.1) wins.
    deduped_sub = _dedupe_same_height_specs([wall_specs[0], wall_specs[2]])
    assert [s.z_fraction for s in deduped_sub] == [0.3]

    # Pore / void sites and dissociative specs stay distinct across all z_fractions.
    pore_specs = [
        make_placement_spec(i, site_index=1, site_type="pore", z_fraction=zf)
        for i, zf in enumerate((0.1, 0.3, 0.5, 0.7))
    ]
    assert [s.z_fraction for s in _dedupe_same_height_specs(pore_specs)] == [
        0.1,
        0.3,
        0.5,
        0.7,
    ]
    void_flagged = [
        make_placement_spec(i, site_index=2, site_type="hollow", z_fraction=zf)
        for i, zf in enumerate((0.1, 0.3, 0.5))
    ]
    assert [
        s.z_fraction
        for s in _dedupe_same_height_specs(
            void_flagged, site_is_void=lambda idx: idx == 2
        )
    ] == [0.1, 0.3, 0.5]
    dissoc_specs = [
        make_placement_spec(
            i,
            site_index=0,
            site_type="hollow",
            orientation_type="dissociative",
            z_fraction=zf,
        )
        for i, zf in enumerate((0.1, 0.3, 0.5, 0.7, 0.9))
    ]
    assert [s.z_fraction for s in _dedupe_same_height_specs(dissoc_specs)] == [
        0.5,
        0.7,
        0.9,
    ]


def test_build_batch_placement_specs_honors_z_fraction_target():
    """Caller z_fraction_target overrides prioritize the requested height shell."""
    for round_robin in (False, True):
        high = _build_specs(
            n_desired=6, round_robin_sites=round_robin, z_fraction_target=0.9
        )
        assert high[0].z_fraction == pytest.approx(0.9)

        mid = _build_specs(
            n_desired=6, round_robin_sites=round_robin, z_fraction_target=0.7
        )
        assert mid[0].z_fraction == pytest.approx(0.7)

    dissoc = _build_specs(
        n_desired=6,
        dissociative=True,
        n_hollow_pairs=4,
        z_fraction_target=0.9,
    )
    assert dissoc[0].z_fraction == pytest.approx(0.9)


def test_apportion_conformer_draws_fills_zero_weight_on_saturation():
    """Zero-weight conformers absorb remaining draws once positive-weight conformers saturate."""
    from metalsurfer.placement.policy import _apportion_conformer_draws

    # Positive-weight conformer saturates at 30; remaining 5 spread deterministically across 1..9.
    counts = _apportion_conformer_draws(35, [1.0] + [0.0] * 9, max_per_conformer=30)
    assert sum(counts) == 35
    assert counts[0] == 30
    assert counts[1:] == [1, 1, 1, 1, 1, 0, 0, 0, 0]

    # Remainder tie-breaking when positive-weight conformers are unsaturated must NOT spill into 0-weight.
    unsaturated = _apportion_conformer_draws(5, [1.0, 1.0, 0.0], max_per_conformer=10)
    assert unsaturated == [3, 2, 0]

    # End-to-end: n_conformers=10, n_per_conf=30 (10 wall sites * 3 wall z_fractions),
    # n_desired=35 with infinite energies on conformers 1..9 must still return 35 specs.
    specs = _build_specs(
        n_conformers=10,
        site_indices=list(range(10)),
        site_type_for_index=_site_type_atop,
        shape="atomic",
        n_binders=0,
        flat_aromatic=False,
        n_desired=35,
        conformer_energies=[0.0] + [float("inf")] * 9,
        conformer_weighting="boltzmann",
    )
    assert len(specs) == 35
    assert sum(1 for s in specs if s.conformer_index == 0) == 30
    assert sum(1 for s in specs if s.conformer_index > 0) == 5


def test_covered_mixed_porous_bucket_opens_on_target_z_fraction():
    """Mixed pore+atop covered buckets (round_robin_sites=False) open on z_fraction=0.5."""
    from metalsurfer.placement.policy import _round_robin_height_order

    # Direct check on _round_robin_height_order with round_robin_sites=False.
    bucket = [
        make_placement_spec(i, site_index=0, site_type="pore", z_fraction=zf)
        for i, zf in enumerate(_Z_FRACTIONS)
    ] + [
        make_placement_spec(
            len(_Z_FRACTIONS) + i, site_index=1, site_type="atop", z_fraction=zf
        )
        for i, zf in enumerate(_WALL_Z_FRACTIONS)
    ]
    ordered = _round_robin_height_order(
        bucket,
        list(range(len(bucket))),
        round_robin_sites=False,
        site_rank={0: 0, 1: 1},
    )
    assert ordered[0].z_fraction == pytest.approx(0.5)
    z_order = list(dict.fromkeys(round(float(s.z_fraction), 5) for s in ordered))
    assert z_order.index(0.5) < z_order.index(0.3) < z_order.index(0.1)

    # End-to-end covered bucket combining a void pore and wall atop under one occupancy count bin.
    specs = _build_specs(
        site_indices=[0, 1],
        site_type_for_index=lambda idx: "pore" if idx == 0 else "atop",
        site_is_void_for_index=lambda idx: idx == 0,
        site_bin_for_index=lambda _idx: "1",
        round_robin_sites=False,
        n_desired=8,
    )
    assert specs[0].z_fraction == pytest.approx(0.5)
    seen_z = [round(float(s.z_fraction), 5) for s in specs]
    assert seen_z.index(0.5) < min(
        (seen_z.index(z) for z in (0.1, 0.3) if z in seen_z), default=len(seen_z)
    )


def test_resolve_conformer_weights_warn_once_branches_and_require_num_placements(
    caplog,
):
    import logging

    from metalsurfer._logging import reset_warned_once
    from metalsurfer.placement.policy import resolve_conformer_weights
    from metalsurfer.workflow.shared import require_num_placements

    reset_warned_once()
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.policy"):
        assert (
            resolve_conformer_weights(
                n_conformers=2, conformer_energies=None, conformer_weighting="boltzmann"
            )
            is None
        )
        assert (
            resolve_conformer_weights(
                n_conformers=2,
                conformer_energies=[0.0],
                conformer_weighting="boltzmann",
            )
            is None
        )
        w_nf = resolve_conformer_weights(
            n_conformers=2,
            conformer_energies=[0.0, float("nan")],
            conformer_weighting="boltzmann",
        )
        assert w_nf == [1.0, 0.0]
        assert (
            resolve_conformer_weights(
                n_conformers=2,
                conformer_energies=[float("nan"), float("nan")],
                conformer_weighting="boltzmann",
            )
            is None
        )
    text = caplog.text
    assert "no conformer energies" in text
    assert "1 energies for 2 conformers" in text
    assert "non-finite conformer energies" in text
    assert "degenerate or unusable" in text

    with pytest.raises(ValueError, match="num_placements must be set"):
        require_num_placements(AdsorptionConfig(num_placements=None), "in test")
    assert require_num_placements(AdsorptionConfig(num_placements=7)) == 7

    from metalsurfer.placement.policy import _weighted_conformer_order

    specs = [make_placement_spec(i, conformer_index=i) for i in range(3)]
    assert [
        s.conformer_index for s in _weighted_conformer_order(specs, [0.0, 1.0, 1.0], 2)
    ] == [1, 2]
