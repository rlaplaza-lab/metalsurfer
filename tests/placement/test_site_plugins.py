"""Site generator plugin registry, composition, and placement contracts."""

from collections import Counter
from dataclasses import fields, replace

import numpy as np
import pytest
from ase.build import molecule

from metalsurfer.config import SITE_GENERATOR_OPTIONS, AdsorptionConfig
from metalsurfer.models import PlacementSpec
from metalsurfer.placement.generators import (
    enumerate_placement_specs,
    generate_placements_from_specs,
)
from metalsurfer.placement.site_coords import mic_support_positions
from metalsurfer.placement.site_enumeration import get_unified_sites
from metalsurfer.placement.site_plugins import (
    SITE_GENERATORS,
    RollingProbeGenerator,
    SiteCandidateBatch,
    SiteGenerationContext,
    TopologyGenerator,
    VoronoiGenerator,
    resolve_site_generators,
    resolved_site_generator_name,
    resolved_site_generator_names,
)
from metalsurfer.placement.site_types import Site

from ..conftest import make_nanoparticle, make_porous_framework, make_slab
from ._helpers import PLUGIN_MATERIAL_CASES, SLAB_HOLLOW_PLUGINS


def test_registry_matches_config_options():
    assert SITE_GENERATORS == ("rolling_probe", "voronoi", "topology")
    assert SITE_GENERATOR_OPTIONS == ("auto",) + SITE_GENERATORS


def test_auto_defaults_and_composition_by_material():
    assert resolved_site_generator_names("auto", "slab") == ("rolling_probe",)
    assert resolved_site_generator_names("auto", "nanoparticle") == ("rolling_probe",)
    assert resolved_site_generator_names("auto", "porous") == (
        "rolling_probe",
        "voronoi",
    )
    assert resolved_site_generator_names("auto", "porous", include_voids=False) == (
        "rolling_probe",
    )
    assert resolved_site_generator_name("auto", "slab") == "rolling_probe"
    assert resolved_site_generator_name("topology", "slab") == "topology"
    assert resolved_site_generator_name("voronoi", "porous") == "voronoi"


@pytest.mark.parametrize(
    ("name", "material_type", "cls"),
    [
        ("auto", "slab", RollingProbeGenerator),
        ("auto", "nanoparticle", RollingProbeGenerator),
        ("rolling_probe", "slab", RollingProbeGenerator),
        ("rolling_probe", "nanoparticle", RollingProbeGenerator),
        ("rolling_probe", "porous", RollingProbeGenerator),
        ("voronoi", "porous", VoronoiGenerator),
        ("topology", "slab", TopologyGenerator),
        ("topology", "nanoparticle", TopologyGenerator),
    ],
)
def test_resolve_plugin(name, material_type, cls):
    assert [
        type(g)
        for g in resolve_site_generators(name, material_type, include_voids=False)
    ] == [cls]


def test_resolve_site_generators_composes_porous_auto():
    gens = resolve_site_generators("auto", "porous", include_voids=True)
    assert [type(g) for g in gens] == [RollingProbeGenerator, VoronoiGenerator]
    wall_only = resolve_site_generators("auto", "porous", include_voids=False)
    assert [type(g) for g in wall_only] == [RollingProbeGenerator]


def test_unknown_and_incompatible_raise():
    with pytest.raises(ValueError, match="Unknown site_generator"):
        resolve_site_generators("not_a_real_plugin", "slab")
    with pytest.raises(ValueError, match="Unknown site_generator"):
        resolve_site_generators("adaptive_grid", "slab")
    with pytest.raises(ValueError, match="incompatible"):
        resolve_site_generators("topology", "porous")
    with pytest.raises(ValueError, match="incompatible"):
        resolve_site_generators("voronoi", "slab")
    with pytest.raises(ValueError, match="incompatible"):
        resolve_site_generators("voronoi", "nanoparticle")


@pytest.mark.parametrize(
    ("material_type", "explicit", "factory"),
    [
        ("slab", "rolling_probe", make_slab),
        ("nanoparticle", "rolling_probe", make_nanoparticle),
    ],
)
def test_auto_matches_explicit_plugin_open_materials(material_type, explicit, factory):
    atoms = factory()
    auto = get_unified_sites(atoms, material_type=material_type, site_generator="auto")
    named = get_unified_sites(
        atoms, material_type=material_type, site_generator=explicit
    )
    assert len(auto) == len(named) > 0
    assert [s.site_type for s in auto] == [s.site_type for s in named]


def test_porous_auto_equals_rolling_probe_plus_voronoi():
    atoms = make_porous_framework()
    auto = get_unified_sites(atoms, material_type="porous", site_generator="auto")
    wall = get_unified_sites(
        atoms, material_type="porous", site_generator="rolling_probe"
    )
    void = get_unified_sites(atoms, material_type="porous", site_generator="voronoi")
    wall_only_auto = get_unified_sites(
        atoms,
        material_type="porous",
        site_generator="auto",
        include_voids=False,
    )
    assert wall and all(s.kind == "wall" for s in wall)
    assert void and all(s.kind == "void" and s.site_type == "pore" for s in void)
    assert Counter(s.site_type for s in auto) == Counter(
        s.site_type for s in wall + void
    )
    assert len(wall_only_auto) == len(wall)


@pytest.mark.parametrize(
    ("material_type", "name", "factory"),
    PLUGIN_MATERIAL_CASES,
)
def test_all_plugins_share_batch_and_site_contract(material_type, name, factory):
    """Every plugin emits SiteCandidateBatch; enumerator yields placement-ready Sites."""
    core = {"vertices", "source_hints", "atom_indices"}
    enrich = {"normals", "clearances"}
    names = {f.name for f in fields(SiteCandidateBatch)}
    assert core <= names
    assert enrich <= names
    assert "env_fingerprints" not in names

    atoms = factory()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    ctx = SiteGenerationContext(
        positions=pos,
        cell=cell,
        pbc=pbc,
        symbols=list(atoms.get_chemical_symbols()),
        material_type=material_type,
        probe_radius=1.0,
        contact_tolerance=0.12,
        void_min_clearance=1.5,
        top_layer_tolerance=1.0,
        n_jobs=1,
    )
    batch = resolve_site_generators(name, material_type, include_voids=False)[
        0
    ].generate(ctx)
    assert isinstance(batch, SiteCandidateBatch)
    n = len(batch.vertices)
    assert n > 0
    assert len(batch.source_hints) == n
    assert len(batch.atom_indices) == n
    assert batch.normals is not None and len(batch.normals) == n
    assert batch.clearances is not None and len(batch.clearances) == n

    sites = get_unified_sites(
        atoms,
        site_generator=name,
        n_jobs=1,
        material_type=material_type,
    )
    assert sites
    assert all(isinstance(s, Site) for s in sites)
    for s in sites:
        assert s.xyz.shape == (3,)
        assert s.normal.shape == (3,)
        assert len(s.env_fingerprint) == 3
        assert s.site_type
        assert s.tangent_basis is not None
        assert np.asarray(s.tangent_basis).shape == (2, 3)
        assert s.clearance is not None


def test_slab_topology_emits_nonempty_supports():
    slab = make_slab(nx=3, ny=3, n_layers=2)
    ctx = SiteGenerationContext(
        positions=slab.get_positions(),
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=np.array([True, True, False]),
        symbols=list(slab.get_chemical_symbols()),
        material_type="slab",
        top_layer_tolerance=1.0,
        n_jobs=1,
    )
    batch = resolve_site_generators("topology", "slab", include_voids=False)[
        0
    ].generate(ctx)
    assert any(h.startswith("topology_") for h in batch.source_hints)
    for hint, atoms in zip(batch.source_hints, batch.atom_indices, strict=True):
        if hint.startswith("topology_"):
            assert atoms
    sites = get_unified_sites(
        slab, material_type="slab", site_generator="topology", n_jobs=1
    )
    assert all(s.slab_indices for s in sites)


def _support_plane_lifts(
    batch: SiteCandidateBatch,
    positions: np.ndarray,
    *,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> list[float]:
    assert batch.normals is not None
    lifts: list[float] = []
    pos = np.asarray(positions, dtype=float)
    for i, support in enumerate(batch.atom_indices):
        if not support:
            continue
        n_hat = np.asarray(batch.normals[i], dtype=float)
        nrm = float(np.linalg.norm(n_hat))
        if nrm < 1e-8:
            continue
        n_hat = n_hat / nrm
        vert = np.asarray(batch.vertices[i], dtype=float)
        supp = mic_support_positions(vert, pos, support, cell=cell, pbc=pbc)
        if len(supp) == 0:
            continue
        support_h = float(np.max(supp @ n_hat))
        lifts.append(float(np.dot(vert, n_hat) - support_h))
    return lifts


@pytest.mark.parametrize(
    ("plugin", "material_type", "factory"),
    [
        ("rolling_probe", "slab", make_slab),
        ("rolling_probe", "porous", make_porous_framework),
        ("topology", "slab", make_slab),
    ],
)
def test_wall_plugins_emit_unlifted_anchors(plugin, material_type, factory):
    atoms = factory()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    ctx = SiteGenerationContext(
        positions=pos,
        cell=cell,
        pbc=pbc,
        symbols=list(atoms.get_chemical_symbols()),
        material_type=material_type,
        n_jobs=1,
    )
    batch = resolve_site_generators(plugin, material_type, include_voids=False)[
        0
    ].generate(ctx)
    lifts = _support_plane_lifts(batch, pos, cell=cell, pbc=pbc)
    assert lifts, f"{plugin} emitted no supported anchors"
    assert max(lifts) <= 1e-5


def test_voronoi_porous_emits_only_free_volume_voids():
    atoms = make_porous_framework()
    ctx = SiteGenerationContext(
        positions=atoms.get_positions(),
        cell=np.asarray(atoms.get_cell(), dtype=float),
        pbc=np.array([True, True, True]),
        symbols=list(atoms.get_chemical_symbols()),
        material_type="porous",
        void_min_clearance=1.5,
        n_jobs=1,
    )
    batch = resolve_site_generators("voronoi", "porous", include_voids=False)[
        0
    ].generate(ctx)
    assert len(batch.vertices) > 0
    assert all(len(support) == 0 for support in batch.atom_indices)
    sites = get_unified_sites(
        atoms, material_type="porous", site_generator="voronoi", n_jobs=1
    )
    assert sites
    assert all(s.site_type == "pore" and s.kind == "void" for s in sites)
    assert all(len(s.slab_indices) == 0 for s in sites)


@pytest.mark.parametrize(("material_type", "plugin", "factory"), PLUGIN_MATERIAL_CASES)
def test_plugins_materialize_clash_free(material_type, plugin, factory):
    atoms = factory()
    cfg = AdsorptionConfig(
        site_generator=plugin,
        seed=0,
        num_conformers=1,
        num_placements=8,
        n_jobs=1,
        slab_relaxation_mode="none",
    )
    ads = molecule("H2")
    specs = enumerate_placement_specs(
        [ads], atoms, cfg, "H2", n_desired=8, seed=0, material_type=material_type
    )
    assert specs
    results = generate_placements_from_specs(
        specs, [ads], atoms, cfg, smiles="H2", material_type=material_type
    )
    from metalsurfer.placement.geometry import check_initial_placement_distance

    placed_ok = [pair for pair, _reason in results if pair is not None]
    assert len(placed_ok) >= max(4, len(specs) // 2), (
        f"{material_type}/{plugin}: only {len(placed_ok)}/{len(specs)} materialized"
    )
    for placed_atoms, _desc in placed_ok:
        ok, min_d, reason = check_initial_placement_distance(
            placed_atoms,
            atoms,
            min_distance=cfg.min_initial_distance,
            min_contact_ratio=cfg.min_contact_ratio,
            material_type=material_type,
        )
        assert ok, (
            f"{material_type}/{plugin}: clash check failed ({reason}, min_d={min_d})"
        )


def test_voronoi_voids_n_jobs_deterministic():
    atoms = make_porous_framework()
    serial = get_unified_sites(
        atoms, material_type="porous", site_generator="voronoi", n_jobs=1
    )
    parallel = get_unified_sites(
        atoms, material_type="porous", site_generator="voronoi", n_jobs=2
    )
    assert len(serial) == len(parallel) > 0
    assert sorted(tuple(np.round(s.xyz, 6)) for s in serial) == sorted(
        tuple(np.round(s.xyz, 6)) for s in parallel
    )


@pytest.mark.parametrize(("material_type", "plugin", "factory"), PLUGIN_MATERIAL_CASES)
def test_plugins_n_tuplet_expands_and_materializes(material_type, plugin, factory):
    """n-tuplet sampling expands to the clustered lattice and places >=2 clash-free."""
    from metalsurfer.placement.site_context import (
        resolve_site_context_for_sampling,
        site_context_for_sampling,
        skip_symmetry_for_sampling,
    )

    atoms = factory()
    cfg = AdsorptionConfig(
        site_generator=plugin,
        seed=0,
        num_conformers=1,
        num_placements=8,
        n_jobs=1,
        slab_relaxation_mode="none",
        saturation_molecules_per_step=2,
    )
    assert (
        skip_symmetry_for_sampling(
            symmetry_broken=False,
            slab_for_sites=atoms,
            full_slab=atoms,
            config=cfg,
        )
        is True
    )
    pruned_cfg = replace(cfg, saturation_molecules_per_step=1)
    reduced = resolve_site_context_for_sampling(
        atoms, pruned_cfg, symmetry_broken=False, material_type=material_type
    )
    sampling = site_context_for_sampling(
        atoms, cfg, reduced, material_type=material_type
    )
    assert sampling.clustered_sites is not None
    assert len(sampling.sites) == len(sampling.clustered_sites)
    assert len(sampling.sites) >= 2

    ads = molecule("H2")
    specs = enumerate_placement_specs(
        [ads],
        atoms,
        cfg,
        "H2",
        n_desired=8,
        seed=0,
        site_context=sampling,
        material_type=material_type,
    )
    assert len(specs) >= 2
    site_indices = {s.site_index for s in specs if s.site_index is not None}
    assert len(site_indices) >= 2
    results = generate_placements_from_specs(
        specs,
        [ads],
        atoms,
        cfg,
        smiles="H2",
        site_context=sampling,
        material_type=material_type,
    )
    ok = [pair for pair, _reason in results if pair is not None]
    assert len(ok) >= 2


@pytest.mark.parametrize(("material_type", "plugin", "factory"), PLUGIN_MATERIAL_CASES)
def test_plugins_multimol_share_catalog_materialize(material_type, plugin, factory):
    """Two molecules share one SiteContext and both materialize clash-free."""
    from metalsurfer.placement.site_context import resolve_site_context_for_sampling

    atoms = factory()
    cfg = AdsorptionConfig(
        site_generator=plugin,
        seed=0,
        num_conformers=1,
        num_placements=6,
        n_jobs=1,
        slab_relaxation_mode="none",
        multi_molecule_saturation=True,
    )
    shared = resolve_site_context_for_sampling(
        atoms, cfg, symmetry_broken=False, material_type=material_type
    )
    assert shared.sites

    h2 = molecule("H2")
    co = molecule("CO")
    for ads, smiles in ((h2, "H2"), (co, "CO")):
        specs = enumerate_placement_specs(
            [ads],
            atoms,
            cfg,
            smiles,
            n_desired=6,
            seed=0,
            site_context=shared,
            material_type=material_type,
        )
        assert specs
        results = generate_placements_from_specs(
            specs,
            [ads],
            atoms,
            cfg,
            smiles=smiles,
            site_context=shared,
            material_type=material_type,
        )
        assert any(pair is not None for pair, _reason in results)


@pytest.mark.parametrize("plugin", SLAB_HOLLOW_PLUGINS)
def test_slab_plugins_emit_hollows_for_dissociative(plugin):
    from metalsurfer.placement.site_enumeration import get_hollow_sites_for_adatoms

    hollows = get_hollow_sites_for_adatoms(
        make_slab(nx=3, ny=3, n_layers=3),
        site_generator=plugin,
        n_jobs=1,
        material_type="slab",
    )
    assert hollows
    assert all(s.site_type in ("hollow", "pore") for s in hollows)
    assert all(s.slab_indices for s in hollows if s.site_type == "hollow")


def test_porous_rolling_probe_materializes_with_contact_solve():
    """MOF wall-near catalog contact-solves; it is not a pore fractional window."""
    from metalsurfer.placement.pose import _pose_from_spec
    from metalsurfer.placement.pose.height import _height_above_supports
    from metalsurfer.placement.site_context import resolve_site_context_for_sampling

    atoms = make_porous_framework()
    cfg = AdsorptionConfig(
        site_generator="rolling_probe",
        seed=0,
        num_conformers=1,
        num_placements=8,
        n_jobs=1,
        slab_relaxation_mode="none",
    )
    ctx = resolve_site_context_for_sampling(
        atoms, cfg, symmetry_broken=False, material_type="porous"
    )
    wall_indices = [
        i for i, s in enumerate(ctx.sites) if s.site_type != "pore" and s.slab_indices
    ]
    assert wall_indices, "rolling_probe MOF catalog has no wall-near sites"
    ads = molecule("H2O")
    o_idx = list(ads.get_chemical_symbols()).index("O")
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    sample_indices = wall_indices[:10]
    materialized = 0
    for wall_idx in sample_indices:
        site = ctx.sites[wall_idx]
        assert site.site_type != "pore"
        spec = PlacementSpec(
            conformer_index=0,
            orientation_type="EN-down",
            face_flip=False,
            en_atom_index=o_idx,
            site_index=wall_idx,
            site_type=str(site.site_type),
            tilt_deg=0.0,
            azimuth_deg=0.0,
            azimuth_in_plane_deg=0.0,
            z_fraction=0.5,
            placement_index=0,
        )
        pose_ctx, fail = _pose_from_spec(
            ads, spec, atoms, cfg, "O", site_context=ctx, material_type="porous"
        )
        if fail == "infeasible_pose" or pose_ctx is None:
            continue
        assert fail is None
        materialized += 1
        n_hat = np.asarray(pose_ctx.normal, dtype=float)
        n_hat = n_hat / float(np.linalg.norm(n_hat))
        support_h = _height_above_supports(
            site,
            pos,
            n_hat,
            reduce="max",
            fallback=float(pose_ctx.surface_ref),
            cell=cell,
            pbc=pbc,
        )
        site_h = float(np.dot(np.asarray(site.xyz, dtype=float), n_hat))
        assert site_h == pytest.approx(support_h, abs=1e-6)
        atom_h = (
            pose_ctx.rotated_pos
            + np.array([pose_ctx.pose.x_abs, pose_ctx.pose.y_abs, pose_ctx.pose.z_abs])
        ) @ n_hat
        assert float(np.min(atom_h)) >= support_h - 0.05
    assert materialized >= max(1, len(sample_indices) // 2)


def test_voronoi_generator_24_vertex_symmetric_cage_normal_not_truncated():
    """First coordination shell > 12 atoms must not truncate at k_shell=12."""
    from itertools import permutations, product

    # 24-vertex truncated octahedron centered at (6, 6, 6) inside a 12 Å cubic cell.
    offsets: set[tuple[float, float, float]] = set()
    for perm in set(permutations((0.0, 1.5, 3.0))):
        for signs in product((-1.0, 1.0), repeat=3):
            offsets.add((perm[0] * signs[0], perm[1] * signs[1], perm[2] * signs[2]))
    pts = np.array(sorted(offsets), dtype=float) + np.array([6.0, 6.0, 6.0])
    assert len(pts) == 24
    ctx = SiteGenerationContext(
        positions=pts,
        cell=np.diag([12.0, 12.0, 12.0]),
        pbc=np.array([True, True, True]),
        symbols=["C"] * len(pts),
        material_type="porous",
        void_min_clearance=2.0,
    )
    batch = VoronoiGenerator().generate(ctx)
    assert len(batch.vertices) >= 1
    center_idx = int(
        np.argmin(np.linalg.norm(batch.vertices - [6.0, 6.0, 6.0], axis=1))
    )
    assert batch.normals is not None
    # Symmetric cage has zero raw offset -> deterministic fallback normal [0, 0, 1].
    np.testing.assert_allclose(batch.normals[center_idx], [0.0, 0.0, 1.0], atol=1e-9)
