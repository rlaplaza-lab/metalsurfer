"""Shared helpers and golden constants for the placement test package."""

from collections.abc import Sequence

import numpy as np
import pytest
from ase import Atoms

from metalsurfer.config import AdsorptionConfig
from metalsurfer.models import (
    PlacementDescriptor,
    PlacementPose,
    PlacementSpec,
)
from metalsurfer.placement import (
    enumerate_placement_specs,
    generate_placement_from_pose,
    generate_placement_from_spec,
)
from metalsurfer.placement.site_types import Site
from metalsurfer.site_plugin_ids import PLUGIN_ALLOWED_MATERIALS

from ..conftest import (
    make_nanoparticle,
    make_placement_spec,
    make_porous_framework,
    make_slab,
)

TEST_SEED = 0
MIN_HEIGHT_LADDER_STEP = 0.3

_LOCAL_SITE_MATERIAL_PARAMS = [
    ("nanoparticle", make_nanoparticle, 20, 20),
    ("porous", make_porous_framework, 12, 12),
]

_MATERIAL_FACTORIES = {
    "slab": make_slab,
    "nanoparticle": make_nanoparticle,
    "porous": make_porous_framework,
}

MATERIAL_CASES = tuple(_MATERIAL_FACTORIES.items())

# Every allowed (material_type, plugin, factory) pair from PLUGIN_ALLOWED_MATERIALS.
PLUGIN_MATERIAL_CASES = [
    (mat, plugin, _MATERIAL_FACTORIES[mat])
    for plugin, mats in PLUGIN_ALLOWED_MATERIALS.items()
    for mat in sorted(mats)
]

# Wall-near plugins that emit hollows usable for dissociative pairing on slabs.
SLAB_HOLLOW_PLUGINS = ("rolling_probe", "topology")


def _first_successful_placement(
    conformers, slab, config, smiles, n_desired=20, *, material_type="slab"
):
    specs = enumerate_placement_specs(
        conformers,
        slab,
        config,
        smiles,
        n_desired=n_desired,
        material_type=material_type,
    )
    for spec in specs:
        result = generate_placement_from_spec(
            spec,
            conformers,
            slab,
            config,
            smiles=smiles,
            material_type=material_type,
        )
        if result is not None:
            return spec, result
    return None, None


def _generate_placements(
    conformers, slab, config, smiles=None, n_desired=30, *, material_type="slab"
):
    specs = enumerate_placement_specs(
        conformers, slab, config, smiles, n_desired, material_type=material_type
    )
    results = []
    for spec in specs:
        result = generate_placement_from_spec(
            spec,
            conformers,
            slab,
            config,
            smiles=smiles,
            material_type=material_type,
        )
        if result is not None:
            results.append((spec, result[0], result[1]))
    return results


def _pose_from_descriptor(descriptor: PlacementDescriptor) -> PlacementPose:
    return PlacementPose(
        conformer_index=descriptor.conformer_index,
        site_index=descriptor.site_index,
        site_type=descriptor.site_type,
        placement_index=descriptor.placement_index,
        quat_w=float(descriptor.quat_w),
        quat_x=float(descriptor.quat_x),
        quat_y=float(descriptor.quat_y),
        quat_z=float(descriptor.quat_z),
        x_abs=float(descriptor.x_abs),
        y_abs=float(descriptor.y_abs),
        z_fraction=float(descriptor.z_fraction),
        z_abs=float(descriptor.z_abs),
        orientation_type=descriptor.orientation_type,
        face_flip=descriptor.face_flip,
        en_atom_index=descriptor.en_atom_index,
        tilt_deg=descriptor.tilt_deg,
        azimuth_deg=descriptor.azimuth_deg,
        azimuth_in_plane_deg=descriptor.azimuth_in_plane_deg,
    )


def _identity_round_pose(
    *,
    x_abs: float,
    y_abs: float,
    z_abs: float = 0.0,
    z_fraction: float = 0.5,
    site_type: str = "atop",
    site_index: int = 0,
    quat_w: float = 1.0,
    orientation_type: str = "round",
) -> PlacementPose:
    """Identity-quaternion pose at the given absolute position."""
    return PlacementPose(
        conformer_index=0,
        site_index=site_index,
        site_type=site_type,
        placement_index=0,
        quat_w=quat_w,
        quat_x=0.0,
        quat_y=0.0,
        quat_z=0.0,
        x_abs=x_abs,
        y_abs=y_abs,
        z_fraction=z_fraction,
        z_abs=z_abs,
        orientation_type=orientation_type,
    )


def _assert_replay_matches(
    mode: str,
    adsorbate: Atoms,
    descriptor: PlacementDescriptor,
    spec: PlacementSpec,
    conformers: list[Atoms],
    slab: Atoms,
    config: AdsorptionConfig,
    smiles: str = "O",
    *,
    material_type: str = "slab",
) -> None:
    if mode == "spec":
        replay = generate_placement_from_spec(
            spec,
            conformers,
            slab,
            config,
            smiles=smiles,
            material_type=material_type,
        )
        assert replay is not None
        replayed = replay[0]
    else:
        pose = _pose_from_descriptor(descriptor)
        replay = generate_placement_from_pose(
            pose, conformers, slab, config, material_type=material_type
        )
        assert replay is not None
        replayed = replay[0]
    np.testing.assert_allclose(
        adsorbate.get_positions(), replayed.get_positions(), atol=1e-10
    )


def _site_type_atop(idx: int) -> str:
    return "atop"


def _site_ordering_key(site: Site) -> tuple:
    xyz = np.asarray(site.xyz, dtype=float)
    return (
        float(xyz[0]),
        float(xyz[1]),
        float(xyz[2]),
        str(site.site_type),
        str(site.site_source),
    )


def _make_site(
    xyz,
    site_type="hollow",
    source="topology_hollow",
    *,
    normal=None,
    slab_indices=(0,),
    material_type="slab",
    env_fingerprint=None,
    kind="wall",
    nn_distance=None,
    clearance=None,
    tangent_basis=None,
):
    # Default env_fingerprint: (support_symbols, dist_bins, side_label).
    if normal is None:
        normal = np.array([0.0, 0.0, 1.0])
    if env_fingerprint is None:
        env_fingerprint = (("Ru",), (), 0)
    return Site(
        xyz=np.asarray(xyz, dtype=float),
        normal=np.asarray(normal, dtype=float),
        site_type=site_type,
        slab_indices=tuple(slab_indices),
        material_type=material_type,
        site_source=source,
        env_fingerprint=tuple(env_fingerprint),
        kind=kind,
        nn_distance=nn_distance,
        clearance=clearance,
        tangent_basis=tangent_basis,
    )


def make_hex_ring(radius: float = 1.4, symbol: str = "C") -> Atoms:
    """Planar 6-atom regular ring in the xy plane."""
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    pos = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(6)]
    )
    return Atoms(symbol * 6, positions=pos)


def assert_placements_clash_free(
    placed: list[tuple[Atoms, PlacementDescriptor]],
    substrate: Atoms,
    *,
    material_type: str,
    label: str = "",
) -> None:
    """Assert every placed adsorbate passes distance checks against *substrate*."""
    from metalsurfer.placement.geometry import check_initial_placement_distance

    prefix = f"[{label}] " if label else ""
    for idx, (ads, desc) in enumerate(placed):
        ok, min_d, reason = check_initial_placement_distance(
            ads, substrate, material_type=material_type
        )
        assert ok, (
            f"{prefix}placement {idx} ({desc.site_type}) failed: "
            f"reason={reason}, min_d={min_d:.3f}"
        )


def dissoc_placement_spec(**overrides) -> PlacementSpec:
    return make_placement_spec(
        orientation_type="dissociative",
        site_type="hollow",
        **overrides,
    )


def assert_evenly_spaced_heights(
    heights: Sequence[float],
    *,
    min_step: float = MIN_HEIGHT_LADDER_STEP,
    abs_tol: float = 1e-6,
) -> float:
    """Assert *heights* form a strictly increasing evenly-spaced ladder; return step."""
    vals = [float(h) for h in heights]
    assert len(vals) >= 3, f"expected >= 3 heights, got {len(vals)}"
    steps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    step = steps[0]
    for other in steps[1:]:
        assert other == pytest.approx(step, abs=abs_tol)
    assert step > min_step
    return step


def _tilted_make_slab(nx: int = 3, ny: int = 3):
    """Cu-like slab with a non-Cartesian surface normal (30 deg tilt in yz)."""
    slab = make_slab(nx=nx, ny=ny)
    cell = np.array(slab.get_cell(), dtype=float)
    c = float(np.sqrt(3.0) / 2.0)
    tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -0.5],
            [0.0, 0.5, c],
        ],
        dtype=float,
    )
    cell[:3] = tilt @ cell[:3]
    slab.set_cell(cell)
    pos = slab.get_positions()
    pos[:] = (tilt @ pos.T).T
    slab.set_positions(pos)
    return slab
