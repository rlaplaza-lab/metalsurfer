"""Site generator plugin registry, composition, and placement contracts."""

from collections import Counter
from dataclasses import fields, replace

import numpy as np
import pytest
from ase.build import molecule

from metalsurfer.config import SITE_GENERATOR_OPTIONS, AdsorptionConfig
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

from ..conftest import make_placement_spec, make_porous_framework, make_slab
from ._helpers import (
    PLUGIN_MATERIAL_CASES,
    SLAB_HOLLOW_PLUGINS,
    assert_placements_clash_free,
)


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
    if name == "topology" and material_type == "slab":
        assert any(h.startswith("topology_") for h in batch.source_hints)
        assert all(
            support
            for hint, support in zip(
                batch.source_hints, batch.atom_indices, strict=True
            )
            if hint.startswith("topology_")
        )
        assert all(s.slab_indices for s in sites)
    if name == "voronoi":
        assert all(len(support) == 0 for support in batch.atom_indices)
        assert all(
            s.site_type == "pore" and s.kind == "void" and len(s.slab_indices) == 0
            for s in sites
        )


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
    placed_ok = [pair for pair, _reason in results if pair is not None]
    assert len(placed_ok) >= max(4, len(specs) // 2), (
        f"{material_type}/{plugin}: only {len(placed_ok)}/{len(specs)} materialized"
    )
    assert_placements_clash_free(
        placed_ok, atoms, material_type=material_type, label=f"{material_type}/{plugin}"
    )
    if material_type == "slab":
        z_top = float(np.max(atoms.get_positions()[:, 2]))
        for placed_atoms, _desc in placed_ok:
            pos = np.asarray(placed_atoms.get_positions(), dtype=float)
            assert np.all(np.isfinite(pos))
            assert float(np.min(pos[:, 2])) > z_top


@pytest.mark.parametrize("site_generator", ["voronoi", "rolling_probe"])
def test_voronoi_voids_n_jobs_deterministic(site_generator):
    atoms = make_porous_framework()
    serial = get_unified_sites(
        atoms, material_type="porous", site_generator=site_generator, n_jobs=1
    )
    parallel = get_unified_sites(
        atoms, material_type="porous", site_generator=site_generator, n_jobs=2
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
    type_counts = Counter(str(s.site_type) for s in sampling.sites)
    assert max(type_counts.values()) > 1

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
        placed = [pair for pair, _reason in results if pair is not None]
        assert len(placed) >= max(2, len(specs) // 2), (
            f"{material_type}/{plugin}/{smiles}: only {len(placed)}/{len(specs)} materialized"
        )
        assert_placements_clash_free(
            placed,
            atoms,
            material_type=material_type,
            label=f"{material_type}/{plugin}/{smiles}",
        )


@pytest.mark.parametrize("plugin", SLAB_HOLLOW_PLUGINS)
def test_slab_plugins_emit_hollows_for_dissociative(plugin):
    from metalsurfer.placement.site_enumeration import _get_hollow_sites_for_adatoms

    hollows = _get_hollow_sites_for_adatoms(
        make_slab(nx=3, ny=3, n_layers=3),
        AdsorptionConfig(site_generator=plugin, n_jobs=1),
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
        spec = make_placement_spec(
            0,
            orientation_type="EN-down",
            en_atom_index=o_idx,
            site_index=wall_idx,
            site_type=str(site.site_type),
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


def test_topology_filters_inaccessible_sites_on_concave_np_and_trenched_slab():
    """Topology plugin drops probe-blocked / negative-clearance sites on concave geometries."""
    from ase import Atoms
    from ase.build import fcc100

    probe_r = 1.0
    # 1. Concave Cu nanoparticle: 3x3x3 cubic lattice with top-center atom removed,
    # creating a narrow 1-atom cavity whose dent floor cannot fit a 1.0 Å probe.
    a = 2.55
    np_pts = [
        [i * a, j * a, k * a]
        for i in range(3)
        for j in range(3)
        for k in range(3)
        if not (i == 1 and j == 1 and k == 2)
    ]
    concave_np = Atoms("Cu" * len(np_pts), positions=np_pts, pbc=False)
    np_sites = get_unified_sites(
        concave_np,
        material_type="nanoparticle",
        site_generator="topology",
        probe_radius=probe_r,
        n_jobs=1,
    )
    assert np_sites
    assert all(
        s.clearance is not None and s.clearance >= probe_r - 1e-9 for s in np_sites
    )

    # 2. Trenched Cu(100) slab: remove one row from the top layer so the trench
    # floor falls within top_layer_tolerance=2.5 Å while ridge atoms block probes.
    trenched = fcc100("Cu", size=(4, 4, 4), vacuum=10.0, periodic=True)
    trenched.set_pbc([True, True, False])
    pos = np.asarray(trenched.get_positions(), dtype=float)
    z_top = float(np.max(pos[:, 2]))
    x_vals = sorted({round(float(x), 3) for x in pos[pos[:, 2] > z_top - 0.2, 0]})
    trench_x = x_vals[1]
    keep_atoms = [
        i
        for i in range(len(trenched))
        if not (pos[i, 2] > z_top - 0.2 and abs(pos[i, 0] - trench_x) < 0.2)
    ]
    trenched = trenched[keep_atoms]
    slab_sites = get_unified_sites(
        trenched,
        material_type="slab",
        site_generator="topology",
        probe_radius=probe_r,
        top_layer_tolerance=2.5,
        n_jobs=1,
    )
    assert slab_sites
    assert all(
        s.clearance is not None and s.clearance >= probe_r - 1e-9 for s in slab_sites
    )


def test_topology_slab_protruding_adatom_preserves_terrace_sites():
    """Single protruding adatom must not collapse top-layer metal_nn and drop terrace hollows."""
    from ase import Atoms
    from ase.build import fcc111

    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    top_idx = int(np.argmax(slab.positions[:, 2]))
    adatom = Atoms(
        "Cu",
        positions=[slab.positions[top_idx] + np.array([0.0, 0.0, 2.55])],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    sites = get_unified_sites(
        slab + adatom,
        material_type="slab",
        site_generator="topology",
        top_layer_tolerance=1.5,
        n_jobs=1,
    )
    types = {s.site_type for s in sites}
    assert {"atop", "bridge", "hollow"} <= types


def test_site_generator_factory_parity_with_site_plugin_ids():
    from metalsurfer.placement.site_plugins import _SITE_GENERATOR_FACTORY
    from metalsurfer.site_plugin_ids import SITE_GENERATORS

    assert frozenset(_SITE_GENERATOR_FACTORY) == frozenset(SITE_GENERATORS)
    for name in SITE_GENERATORS:
        gen = _SITE_GENERATOR_FACTORY[name]()
        assert gen.name == name


def test_concat_candidate_batches_single_batch_copies_arrays():
    """Single-batch concat copies vertices, normals, and clearances to prevent aliasing."""
    from metalsurfer.placement.site_plugins import (
        concat_candidate_batches,
        empty_candidate_batch,
    )

    verts = np.array([[1.0, 2.0, 3.0]], dtype=float)
    norms = np.array([[0.0, 0.0, 1.0]], dtype=float)
    clears = np.array([1.25], dtype=float)
    src = SiteCandidateBatch(
        vertices=verts,
        source_hints=["rolling_probe"],
        atom_indices=[(0,)],
        normals=norms,
        clearances=clears,
    )
    merged = concat_candidate_batches([empty_candidate_batch(), src])
    merged.vertices[0, 0] = 99.0
    merged.normals[0, 2] = -1.0
    merged.clearances[0] = 0.0
    assert src.vertices[0, 0] == pytest.approx(1.0)
    assert src.normals[0, 2] == pytest.approx(1.0)
    assert src.clearances[0] == pytest.approx(1.25)


def test_topology_tree_margin_helper():
    """_topology_tree_margin falls back to _SURFACE_COVALENT_RADIUS_FALLBACK on empty radii."""
    from metalsurfer.placement._constants import _SURFACE_COVALENT_RADIUS_FALLBACK
    from metalsurfer.placement.site_plugins import _topology_tree_margin

    assert _topology_tree_margin(np.empty(0, dtype=float), 0.8) == pytest.approx(
        _topology_tree_margin(np.array([_SURFACE_COVALENT_RADIUS_FALLBACK]), 0.8)
    )
    assert _topology_tree_margin(np.array([1.1, 1.5]), 0.8) > _topology_tree_margin(
        np.array([1.1]), 0.8
    )


def test_topology_generator_rejects_invalid_side_policy():
    """#30: TopologyGenerator._generate_slab validates ctx.side_policy explicitly."""
    slab = make_slab()
    ctx = SiteGenerationContext(
        positions=np.asarray(slab.get_positions(), dtype=float),
        cell=np.asarray(slab.get_cell(), dtype=float),
        pbc=np.asarray(slab.get_pbc(), dtype=bool),
        symbols=list(slab.get_chemical_symbols()),
        material_type="slab",
        side_policy="top",  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="Unknown side_policy"):
        TopologyGenerator().generate(ctx)
