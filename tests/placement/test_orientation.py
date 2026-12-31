"""Adsorbate orientation strategies and parallel-fraction estimation."""

import logging

import numpy as np
import pytest

from metalsurfer.config import AdsorptionConfig
from metalsurfer.conformers import create_conformers_from_smiles
from metalsurfer.models import PlacementSpec
from metalsurfer.placement import (
    enumerate_placement_specs,
)
from metalsurfer.placement.orientation import (
    _adsorbate_binder_indices,
    _estimate_parallel_fraction,
    _is_flat_aromatic,
    _marked_binders,
    _parse_smiles_metadata,
    orient_from_spec,
)

from ..conftest import (
    make_placement_spec,
    make_slab,
)
from ._helpers import make_hex_ring


def test_flat_aromatic_detection_requires_ring_and_en_atoms():
    for smi, expected in (
        ("c1(C=O)cc(OC)c(O)cc1", True),
        ("c1ccccc1", False),
        ("CCO", False),
    ):
        meta = _parse_smiles_metadata(smi)
        assert meta is not None
        assert _is_flat_aromatic("flat", smi, list(meta[0])) is expected


def test_flat_aromatic_specs_include_parallel_and_en_down_when_applicable():
    slab = make_slab()
    config = AdsorptionConfig(
        num_placements=24,
        flat_aromatic_parallel_fraction=0.5,
    )
    result = create_conformers_from_smiles(
        "c1(C=O)cc(OC)c(O)cc1",
        config=AdsorptionConfig(num_conformers=3),
    )
    assert result is not None
    conformers, _ = result

    specs = enumerate_placement_specs(
        conformers,
        slab,
        config,
        "c1(C=O)cc(OC)c(O)cc1",
        n_desired=24,
        material_type="slab",
    )
    kinds = {spec.orientation_type for spec in specs}
    assert "parallel" in kinds
    assert "EN-down" in kinds


@pytest.mark.parametrize(
    "symbols, smiles, expected",
    [
        (["C"] * 6 + ["H"] * 6, "c1ccccc1", 0.8),
        (["C"] * 5 + ["N"] + ["H"] * 5, "c1ccncc1", 0.3),
        (["C"] * 6 + ["O"] + ["H"] * 6, "c1ccccc1O", 0.3),
        (["C"] * 6 + ["N", "O"] + ["H"] * 6, "c1ccc(O)c(N)c1", 0.5),
        (["C"] * 6 + ["H"] * 6, None, 0.8),
        (["C"] * 5 + ["N"] + ["H"] * 5, None, 0.3),
        (["C"] * 4 + ["N", "O"] + ["H"] * 4, None, 0.3),
        (["C"] * 8 + ["N", "O"] + ["H"] * 8, None, 0.5),
        (["O", "O", "H", "H"], "OO", 0.5),
        (["O", "O", "H", "H"], None, 0.5),
    ],
)
def test_estimate_parallel_fraction(symbols, smiles, expected):
    frac = _estimate_parallel_fraction(symbols, smiles=smiles)
    assert frac == expected


@pytest.mark.parametrize(
    ("shape", "symbols", "expected"),
    [
        ("flat", ["C"] * 5 + ["N"] + ["H"] * 5, True),
        ("flat", ["C"] * 6 + ["H"] * 6, False),
        ("round", ["C", "O", "H", "H"], False),
        ("linear", ["C", "O"], False),
    ],
    ids=[
        "flat_with_binder",
        "flat_no_binder",
        "round_with_binder",
        "linear_with_binder",
    ],
)
def test_is_flat_aromatic_without_smiles(shape, symbols, expected):
    assert _is_flat_aromatic(shape, None, symbols) is expected


def test_marked_binder_indices_from_smiles():
    """Charged atoms (no tags) and tags populate the marked-index channel."""
    assert _marked_binders(None) == ((), False)
    # Benzyl cation: charge on the benzylic carbon (heavy idx 5).
    assert _marked_binders("c1ccc(C[CH2+])cc1") == ((5,), False)
    # Neutral molecule: no marked binders.
    assert _marked_binders("c1ccccc1O") == ((), False)
    # Failed parse falls back to no marked binders.
    assert _marked_binders("not a smiles") == ((), False)


def test_atom_map_tags_are_exclusive_binders():
    """``[atom:map]`` tags override EN/charge binders for EN-down sampling."""
    # Toluene with the methyl carbon tagged: map 1 on heavy idx 5.
    assert _marked_binders("c1ccc(C[CH3:1])cc1") == ((5,), True)
    # Tag present → exclusive: charge at idx 3 is ignored; only the tag.
    meta = _parse_smiles_metadata("O[CH2:1]C[CH2+]")
    assert meta is not None
    assert (meta[2], meta[3]) == ((1,), (3,))
    assert _marked_binders("O[CH2:1]C[CH2+]") == ((1,), True)
    assert _adsorbate_binder_indices(["O", "C", "C", "C"], "O[CH2:1]C[CH2+]") == [1]
    # Without tags, charge merges with EN elements.
    assert _adsorbate_binder_indices(["O", "C", "C", "C"], "OCC[CH2+]") == [0, 3]
    # Toluene without a tag: element-only (no binders).
    assert _marked_binders("c1ccc(C)cc1") == ((), False)


def test_tagged_phenol_excludes_oxygen_from_en_down_pool():
    """Tagging the methyl of *p*-cresol drops the phenol O from EN-down."""
    # Oc1ccc(C)cc1 with methyl tagged — heavy: O=0, … methyl C ≈ 6
    smiles = "Oc1ccc(C[CH3:1])cc1"
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    binders = _adsorbate_binder_indices(symbols, smiles)
    assert binders == [6]  # tagged methyl only
    assert "O" not in [symbols[i] for i in binders]


def test_charged_carbocation_counts_as_binder_for_parallel_fraction():
    """Charged atoms raise the binder count for π-stacking estimation.

    Tropylium ([CH+]1C=CC=CC=C1) has one formal charge and no EN element:
    element-only binders would score 0.8 (no binders); with the SMILES
    charge the single binder scores 0.3. Symbols include Hs (as conformers
    do) so the SMILES-derived count is the only source of binders.
    """
    symbols = ["C"] * 7 + ["H"] * 6
    assert _estimate_parallel_fraction(symbols, None) == 0.8
    assert _estimate_parallel_fraction(symbols, "[CH+]1C=CC=CC=C1") == 0.3


def test_atom_map_tag_counts_as_binder_for_parallel_fraction():
    """A ``[C:1]`` tag acts like a binder for π-stacking estimation.

    Tagged toluene has one binder (the methyl carbon, heavy idx 5) and no
    EN element; without the tag the same molecule has no binders.
    """
    symbols = ["C"] * 7 + ["H"] * 8
    assert _estimate_parallel_fraction(symbols, "Cc1ccccc1") == 0.8
    assert _estimate_parallel_fraction(symbols, "[CH3:1]c1ccccc1") == 0.3


def test_flat_aromatic_charged_ring_counts_as_en_for_parallel_detection():
    """A charged aromatic ring heteroatom satisfies the EN gate (pyrylium)."""
    # Pyrylium: aromatic O+ ring — flat_aromatic even without a neutral binder.
    pyr_meta = _parse_smiles_metadata("c1cc[o+]cc1")
    benz_meta = _parse_smiles_metadata("c1ccccc1")
    assert pyr_meta is not None and benz_meta is not None
    assert _is_flat_aromatic("flat", "c1cc[o+]cc1", list(pyr_meta[0]))
    # Neutral benzene stays excluded.
    assert not _is_flat_aromatic("flat", "c1ccccc1", list(benz_meta[0]))


@pytest.mark.parametrize(
    ("smiles", "expected_tagged", "expected_charged"),
    [
        ("c1ccc(C[CH2+])cc1", (), (5,)),
        ("c1ccc(C[CH3:1])cc1", (5,), ()),
    ],
    ids=["charged", "tagged"],
)
def test_marked_and_tagged_indices_address_conformer_atoms(
    smiles, expected_tagged, expected_charged
):
    """Heavy-atom SMILES indices survive conformer generation (AddHs)."""
    result = create_conformers_from_smiles(
        smiles, config=AdsorptionConfig(num_conformers=2, seed=0)
    )
    assert result is not None
    conformers, _ = result
    assert conformers
    meta = _parse_smiles_metadata(smiles)
    assert meta is not None
    tagged, charged = meta[2], meta[3]
    assert tagged == expected_tagged
    assert charged == expected_charged
    for conformer in conformers:
        symbols = list(conformer.get_chemical_symbols())
        for idx in (*tagged, *charged):
            assert 0 <= idx < len(symbols)
            assert symbols[idx] == "C"


def test_en_down_specs_cover_charged_binder_end_to_end():
    """EN-down enumeration treats the charged atom as a contact point.

    Hydroxybenzyl cation has two merged binders: the phenol O (heavy idx 0)
    and the charged benzylic C (heavy idx 6). Policy emits ``en_atom_index``
    over the merged binder list, so binder-list index 1 is the charged
    carbon; materialization orients that binder toward the surface.
    """
    _run_merged_binder_end_to_end(
        smiles="Oc1ccc(C[CH2+])cc1",
        marked_expected=(6,),
        binder_map={0: 0, 1: 6},
        contact_atom_idx=6,
    )


def test_en_down_specs_cover_tagged_binder_end_to_end():
    """EN-down enumeration treats ``[C:1]``-tagged atoms as contact points.

    Toluene has no EN element; tagging the methyl carbon (heavy idx 5) makes
    it the sole binder, so EN-down specs orient that tagged atom toward the
    surface — a sampling-conditioning knob for user-designated binders.
    """
    _run_merged_binder_end_to_end(
        smiles="c1ccc(C[CH3:1])cc1",
        marked_expected=(5,),
        binder_map={0: 5},
        contact_atom_idx=5,
    )


def _run_merged_binder_end_to_end(
    *,
    smiles: str,
    marked_expected: tuple[int, ...],
    binder_map: dict[int, int],
    contact_atom_idx: int,
) -> None:
    from metalsurfer.placement.generators import _spec_grid_info
    from metalsurfer.placement.geometry import (
        _binding_atom_candidates,
        _surface_aligned_rotation,
    )
    from metalsurfer.placement.pose import _pose_from_spec
    from metalsurfer.placement.site_context import _get_unique_sites_for_specs

    slab = make_slab()
    config = AdsorptionConfig(
        num_placements=24,
        flat_aromatic_parallel_fraction=0.5,
    )
    result = create_conformers_from_smiles(
        smiles, config=AdsorptionConfig(num_conformers=2, seed=0)
    )
    assert result is not None
    conformers, _ = result
    symbols = list(conformers[0].get_chemical_symbols())
    marked, exclusive = _marked_binders(smiles)
    assert marked == marked_expected

    ctx = _get_unique_sites_for_specs(slab, config, material_type="slab")
    assert ctx.use_sites and ctx.sites

    # The binder pool merges the EN element and the SMILES marks.
    info = _spec_grid_info(conformers, slab, config, smiles, ctx, material_type="slab")
    assert info.n_binders == len(binder_map)

    specs = enumerate_placement_specs(
        conformers,
        slab,
        config,
        smiles,
        n_desired=24,
        site_context=ctx,
        material_type="slab",
    )
    en_specs = [s for s in specs if s.orientation_type == "EN-down"]
    assert en_specs, "marked molecule must enumerate EN-down specs"
    # Policy emits binder-list indices only when there is more than one
    # binder (None otherwise); sampled indices stay within the merged pool.
    multi_binder = len(binder_map) > 1
    sampled = {s.en_atom_index for s in en_specs}
    assert sampled <= (set(binder_map) if multi_binder else {None})

    # Every binder-list index is reachable: filter (applied during pool
    # collection) selecting one index yields EN-down specs for it. The
    # single-binder policy emits None instead of index 0.
    marked_ei = next(ei for ei, atom in binder_map.items() if atom == contact_atom_idx)
    en_marked: list = []
    for ei in binder_map:
        target = ei if multi_binder else None

        def _keep_target(s: PlacementSpec, t: int | None = target) -> bool:
            return s.orientation_type != "EN-down" or s.en_atom_index == t

        filtered = enumerate_placement_specs(
            conformers,
            slab,
            config,
            smiles,
            n_desired=8,
            site_context=ctx,
            filter_spec=_keep_target,
            material_type="slab",
        )
        en_filtered = [s for s in filtered if s.orientation_type == "EN-down"]
        assert en_filtered
        assert all(s.en_atom_index == target for s in en_filtered)
        if ei == marked_ei:
            en_marked = en_filtered

    # Binder-list index semantics per *binder_map*: the resolved binder
    # points along −normal.
    canonical = conformers[0].get_positions()
    canonical = canonical - canonical.mean(axis=0)
    normal = np.array([0.0, 0.0, 1.0])
    for ei, atom_idx in binder_map.items():
        pos, _R = _surface_aligned_rotation(
            canonical,
            normal,
            symbols,
            en_binder_index=ei,
            marked_indices=marked,
            exclusive_marked=exclusive,
        )
        binder_dir = pos[atom_idx] - pos.mean(axis=0)
        binder_dir /= np.linalg.norm(binder_dir)
        assert float(np.dot(binder_dir, normal)) == pytest.approx(-1.0, abs=1e-9)

    # A marked-binder pose materializes and its contact atom is the expected
    # heavy atom.
    en_spec = en_marked[0]
    conformer = conformers[en_spec.conformer_index].copy()
    pctx, fail = _pose_from_spec(
        conformer, en_spec, slab, config, smiles, site_context=ctx, material_type="slab"
    )
    assert fail is None and pctx is not None
    binders = _binding_atom_candidates(symbols, marked, exclusive=exclusive)
    assert binders
    if en_spec.en_atom_index is not None:
        resolved = binders[int(en_spec.en_atom_index)]
    else:
        n_hat = np.asarray(pctx.normal, dtype=float)
        n_hat = n_hat / np.linalg.norm(n_hat)
        heights = np.asarray(pctx.rotated_pos, dtype=float) @ n_hat
        resolved = int(min(binders, key=lambda i: float(heights[i])))
    assert resolved == contact_atom_idx


def test_principal_axis_rotation_flat_hexagon_stays_near_flat():
    from metalsurfer.placement.geometry import _principal_axis_rotation

    hex_pos = make_hex_ring(radius=1.4, symbol="C").get_positions()
    hex_pos -= hex_pos.mean(axis=0)
    rotated, _R = _principal_axis_rotation(hex_pos, np.array([0.0, 0.0, 1.0]))
    assert float(np.ptp(rotated[:, 2])) == pytest.approx(0.0, abs=1e-12)


def test_principal_axis_rotation_upright_rod_prealigns_flat() -> None:
    from metalsurfer.placement.geometry import _principal_axis_rotation

    # Prolate / linear rod initially standing upright along +z must pre-align flat.
    rod = np.array(
        [[0.0, 0.0, -1.2], [0.0, 0.0, 0.0], [0.0, 0.0, 1.2]],
        dtype=float,
    )
    rotated, _R = _principal_axis_rotation(rod, np.array([0.0, 0.0, 1.0]))
    assert float(np.ptp(rotated[:, 2])) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("smiles", "expected_shape"),
    [
        ("c1ccccc1", "flat"),
        ("C=C", "flat"),
        ("CC", "round"),
        ("CCO", "round"),
        ("CCC", "round"),
        ("CC1(C)C2CCC1(C)C(=O)C2", "round"),
    ],
)
def test_classify_molecule_shape_distinguishes_flat_and_prolate_3d(
    smiles, expected_shape
) -> None:
    from metalsurfer.placement.geometry import _classify_molecule_shape

    res = create_conformers_from_smiles(
        smiles, config=AdsorptionConfig(num_conformers=1, seed=0)
    )
    assert res is not None
    shape, _, _ = _classify_molecule_shape(res[0][0].get_positions())
    assert shape == expected_shape, smiles


def test_physical_parallel_vs_vertical_orientations_benzene_and_acetylene() -> None:
    normal = np.array([0.0, 0.0, 1.0])

    # Benzene: lies flat in xy-plane when parallel; stands upright when vertical.
    bz_res = create_conformers_from_smiles(
        "c1ccccc1", config=AdsorptionConfig(num_conformers=1, seed=0)
    )
    assert bz_res is not None
    bz_pos = bz_res[0][0].get_positions()
    bz_syms = list(bz_res[0][0].get_chemical_symbols())
    par_spec = make_placement_spec(orientation_type="parallel")
    vert_spec = make_placement_spec(orientation_type="vertical")
    bz_par = orient_from_spec(bz_pos, normal=normal, symbols=bz_syms, spec=par_spec)
    bz_vert = orient_from_spec(bz_pos, normal=normal, symbols=bz_syms, spec=vert_spec)
    assert float(np.ptp(bz_par.rotated_pos[:, 2])) < 0.05
    assert float(np.ptp(bz_vert.rotated_pos[:, 2])) > 4.0

    # Acetylene (HC#CH): lies flat when parallel; stands along +z when vertical.
    ac_pos = np.array(
        [[-1.66, 0.0, 0.0], [-0.60, 0.0, 0.0], [0.60, 0.0, 0.0], [1.66, 0.0, 0.0]],
        dtype=float,
    )
    ac_syms = ["H", "C", "C", "H"]
    ac_par = orient_from_spec(ac_pos, normal=normal, symbols=ac_syms, spec=par_spec)
    ac_vert = orient_from_spec(ac_pos, normal=normal, symbols=ac_syms, spec=vert_spec)
    assert float(np.ptp(ac_par.rotated_pos[:, 2])) == pytest.approx(0.0, abs=1e-9)
    assert float(np.ptp(ac_vert.rotated_pos[:, 2])) == pytest.approx(3.32, abs=1e-6)


def test_explicit_mapped_hydrogen_preserved_in_smiles_tags() -> None:
    meta = _parse_smiles_metadata("CO[H:1]")
    assert meta is not None
    tagged = meta[2]
    assert len(tagged) == 1
    assert _marked_binders("CO[H:1]") == (tagged, True)
    assert _adsorbate_binder_indices(["C", "O", "H"], "CO[H:1]") == [tagged[0]]


def test_adsorbate_binder_indices_falls_back_on_smiles_conformer_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mismatched conformer symbols/count must warn and fall back to EN binders."""
    import logging

    # Tagged heavy atom at index 1 is C in "O[CH2:1]C", not O in ["C", "O"].
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.orientation"):
        caplog.clear()
        binders_short = _adsorbate_binder_indices(["C", "O"], "O[CH2:1]C")
    assert binders_short == [1]
    assert "do not match conformer symbols" in caplog.text

    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.orientation"):
        caplog.clear()
        binders_swapped = _adsorbate_binder_indices(["C", "O", "C"], "O[CH2:1]C")
    assert binders_swapped == [1]
    assert "do not match conformer symbols" in caplog.text


@pytest.mark.parametrize("tilt_deg", [0.0, 10.0, 15.0])
def test_surface_aligned_rotation_flips_binder_pointing_up(tilt_deg):
    """Binder near +normal must rotate to point toward the surface (−normal)."""
    from metalsurfer.placement.geometry import _surface_aligned_rotation

    normal = np.array([0.0, 0.0, 1.0])
    angle = np.deg2rad(tilt_deg)
    # C at origin, O tilted slightly from +z (away from surface).
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [np.sin(angle), 0.0, np.cos(angle)],
        ],
        dtype=float,
    )
    out, _R = _surface_aligned_rotation(pos, normal, symbols=["C", "O"])
    com = out.mean(axis=0)
    binder_dir = out[1] - com
    binder_dir /= np.linalg.norm(binder_dir)
    # The alignment rotation maps the binder axis onto -normal exactly,
    # regardless of the initial tilt.
    assert float(np.dot(binder_dir, normal)) == pytest.approx(-1.0, abs=1e-9)


def test_surface_aligned_rotation_noop_when_already_pointing_down():
    from metalsurfer.placement.geometry import _surface_aligned_rotation

    normal = np.array([0.0, 0.0, 1.0])
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
    out, _R = _surface_aligned_rotation(pos, normal, symbols=["C", "O"])
    com = out.mean(axis=0)
    binder_dir = out[1] - com
    binder_dir /= np.linalg.norm(binder_dir)
    assert float(np.dot(binder_dir, normal)) == pytest.approx(-1.0, abs=1e-9)


def test_composed_rotation_reproduces_sequential():
    """R_base @ R_tilt @ canonical must equal the sequentially built rotated_pos."""
    from metalsurfer.placement.geometry import (
        _flat_orientation_from_principal_axis,
        _rotation_with_tilt,
    )

    normal = np.array([0.0, 0.0, 1.0])
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(7, 3))
    pos -= pos.mean(axis=0)
    base_pos, R_base = _flat_orientation_from_principal_axis(
        pos, normal, azimuth_in_plane_deg=37.0, face_flip=True
    )
    rotated, R_tilt = _rotation_with_tilt(
        base_pos, normal, tilt_deg=15.0, azimuth_deg=22.0
    )
    R_total = R_tilt @ R_base
    composed = (R_total @ np.asarray(pos, dtype=float).T).T
    assert np.allclose(composed, rotated, atol=1e-10)


def test_orient_from_spec_rotated_tangent_basis_sets_azimuth_zero():
    """Explicit rotated tangent_basis defines azimuth=0 so tilt stays orthogonal to t1."""
    normal = np.array([0.0, 0.0, 1.0], dtype=float)
    co_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]], dtype=float)
    co_syms = ["C", "O"]

    phi_deg = 60.0
    phi = np.deg2rad(phi_deg)
    t1 = np.array([np.cos(phi), np.sin(phi), 0.0], dtype=float)
    t2 = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=float)
    rotated_basis = np.vstack([t1, t2])

    spec_az0 = make_placement_spec(
        orientation_type="vertical", tilt_deg=45.0, azimuth_deg=0.0
    )
    spec_az_phi = make_placement_spec(
        orientation_type="vertical", tilt_deg=45.0, azimuth_deg=phi_deg
    )

    out_rot_basis = orient_from_spec(
        co_pos,
        normal=normal,
        symbols=co_syms,
        spec=spec_az0,
        tangent_basis=rotated_basis,
    )
    out_default_basis = orient_from_spec(
        co_pos,
        normal=normal,
        symbols=co_syms,
        spec=spec_az_phi,
        tangent_basis=None,
    )
    # Tilt is about t1 (= tangent_basis[0]), so the tilted bond axis stays
    # orthogonal to t1 and matches an explicit +phi azimuth in the default frame.
    bond = out_rot_basis.rotated_pos[1] - out_rot_basis.rotated_pos[0]
    assert float(np.dot(bond, t1)) == pytest.approx(0.0, abs=1e-12)
    assert abs(float(np.dot(bond, t2))) > 0.5
    np.testing.assert_allclose(
        out_rot_basis.rotated_pos, out_default_basis.rotated_pos, atol=1e-12
    )


def test_untagged_smiles_heavy_composition_mismatch_warns_and_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mismatched untagged SMILES warns and falls back; permuted heavy atoms still use SMILES."""
    c4no = ["C"] * 4 + ["N", "O"] + ["H"] * 4
    permuted = ["O", "N"] + ["C"] * 6 + ["H"] * 6
    with caplog.at_level(logging.WARNING, logger="metalsurfer.placement.orientation"):
        # 1. _estimate_parallel_fraction: C4NOH4 has 2 binders / 4 C -> 0.3 SMILES-less.
        # Mismatched naphthalene (10 aromatic atoms) would give 2/10 = 0.2 -> 0.5 without guard.
        caplog.clear()
        assert (
            _estimate_parallel_fraction(c4no, "c1ccc2ccccc2c1")
            == _estimate_parallel_fraction(c4no, None)
            == 0.3
        )
        assert "heavy-atom composition" in caplog.text

        # 2. _is_flat_aromatic: mismatched aromatic/aliphatic SMILES fall back with warning.
        for shape, smi, syms, expected in (
            ("round", "c1ccccc1O", ["C", "C", "O"], False),
            ("flat", "CCO", ["C"] * 5 + ["N"] + ["H"] * 5, True),
        ):
            caplog.clear()
            assert _is_flat_aromatic(shape, smi, syms) is expected
            assert "heavy-atom composition" in caplog.text

        # 3. Permuted-order matching heavy atoms (plus off-by-one H count) keep SMILES metadata.
        caplog.clear()
        assert _estimate_parallel_fraction(permuted, "c1ccc(O)c(N)c1") == 0.5
        assert _is_flat_aromatic("round", "c1ccc(O)c(N)c1", permuted) is True
        assert "heavy-atom composition" not in caplog.text
