"""Seeded regular / disordered systems for site-catalog physics checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from ase.build import (
    bcc100,
    fcc100,
    fcc110,
    fcc111,
    fcc211,
    graphene,
    hcp0001,
    surface,
)
from ase.cluster import Decahedron, Icosahedron, Octahedron
from ase.data import atomic_numbers, covalent_radii
from ase.io import read as ase_read
from ase.spacegroup import crystal

from metalsurfer.site_plugin_ids import PLUGIN_ALLOWED_MATERIALS

from ..conftest import make_nanoparticle, make_porous_framework, mic_delta

Order = Literal["regular", "disordered"]
Material = Literal["slab", "nanoparticle", "porous"]

# Square Si–O channel: O at 3.2 Å from axis so axis NN exceeds pore threshold.
_CHANNEL_A = 12.0
_CHANNEL_C = 8.0
_SIO_BOND = 1.62
_CHANNEL_AXIS_XY = (_CHANNEL_A / 2.0, _CHANNEL_A / 2.0)
_CHANNEL_R_O = 3.2
_CHANNEL_R_SI = _CHANNEL_R_O + _SIO_BOND
_CHANNEL_FREE_RADIUS = _CHANNEL_R_O - float(covalent_radii[atomic_numbers["O"]])


@dataclass(frozen=True)
class SiteSystem:
    name: str
    material_type: Material
    order: Order
    factory: Callable[[], Atoms]
    channel_axis_xy: tuple[float, float] | None = None
    free_radius: float | None = None
    slow: bool = False


def _push_apart_close_pairs(atoms: Atoms, *, min_scale: float = 0.85) -> Atoms:
    """Nudge atoms so every MIC pair is at least *min_scale* × covalent sum."""
    out = Atoms(
        symbols=list(atoms.get_chemical_symbols()),
        positions=np.asarray(atoms.get_positions(), dtype=float).copy(),
        cell=np.asarray(atoms.get_cell(), dtype=float).copy(),
        pbc=np.asarray(atoms.get_pbc(), dtype=bool).copy(),
    )
    pos = np.asarray(out.get_positions(), dtype=float)
    cell = np.asarray(out.get_cell(), dtype=float)
    pbc = np.asarray(out.get_pbc(), dtype=bool)
    radii = np.asarray(
        [float(covalent_radii[atomic_numbers[s]]) for s in out.get_chemical_symbols()],
        dtype=float,
    )
    n = len(pos)
    if n < 2:
        return out
    inv_cell = (
        np.linalg.inv(cell)
        if np.any(pbc) and abs(float(np.linalg.det(cell))) > 1e-12
        else None
    )
    min_d_mat = min_scale * (radii[:, None] + radii[None, :])
    ii, jj = np.triu_indices(n, k=1)
    min_pair = min_d_mat[ii, jj]
    for _ in range(20):
        diff = pos[jj] - pos[ii]
        if inv_cell is not None:
            frac = diff @ inv_cell
            frac[:, pbc] -= np.round(frac[:, pbc])
            diff = frac @ cell
        dist = np.linalg.norm(diff, axis=1)
        close = (dist > 1e-8) & (dist < min_pair)
        if not np.any(close):
            break
        idx_c = np.nonzero(close)[0]
        push = (
            0.5 * ((min_pair[idx_c] - dist[idx_c]) / dist[idx_c])[:, None] * diff[idx_c]
        )
        np.add.at(pos, ii[idx_c], -push)
        np.add.at(pos, jj[idx_c], push)
    out.set_positions(pos)
    return out


def make_regular_slab() -> Atoms:
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_disordered_slab() -> Atoms:
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top = pos[:, 2] > float(np.max(pos[:, 2])) - 0.8
    frac_a = (pos @ np.linalg.inv(cell).T)[:, 0]
    slab = slab[~(top & (frac_a > 0.5))]
    slab.set_pbc([True, True, False])
    slab.rattle(0.15, seed=1)
    return slab


def make_disordered_nanoparticle() -> Atoms:
    """Vacancy-defected Au13 icosahedron (rattled surface, one vertex removed)."""
    atoms = make_nanoparticle()
    keep = [0] + list(range(2, len(atoms)))
    atoms = atoms[keep]
    atoms.rattle(0.12, seed=3)
    atoms.center()
    return atoms


def make_sio_channel(
    *,
    a: float = _CHANNEL_A,
    c: float = _CHANNEL_C,
    r_si: float = _CHANNEL_R_SI,
    r_o: float = _CHANNEL_R_O,
) -> Atoms:
    """Periodic square Si–O channel with tetrahedral Si–O bond length."""
    a = float(a)
    c = float(c)
    cx, cy = a / 2.0, a / 2.0
    r_si = float(r_si)
    r_o = float(r_o)
    symbols: list[str] = []
    positions: list[list[float]] = []
    directions = (
        (1.0, 0.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (0.0, -1.0),
    )
    for z in (c * 0.25, c * 0.75):
        for dx, dy in directions:
            symbols.append("Si")
            positions.append([cx + r_si * dx, cy + r_si * dy, z])
            symbols.append("O")
            positions.append([cx + r_o * dx, cy + r_o * dy, z])
    return Atoms(symbols=symbols, positions=positions, cell=[a, a, c], pbc=True)


def make_disordered_sio_channel() -> Atoms:
    atoms = make_sio_channel()
    atoms.rattle(stdev=0.12, seed=2)
    atoms = _push_apart_close_pairs(atoms, min_scale=0.80)
    axis = np.asarray(_CHANNEL_AXIS_XY, dtype=float)
    xy = np.asarray(atoms.get_positions(), dtype=float)[:, :2]
    assert float(np.min(np.linalg.norm(xy - axis, axis=1))) >= 1.2
    return atoms


def make_pt100_slab() -> Atoms:
    slab = fcc100("Pt", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_pt110_slab() -> Atoms:
    slab = fcc110("Pt", size=(3, 3, 4), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_fe100_slab() -> Atoms:
    slab = bcc100("Fe", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_tio2_110_slab() -> Atoms:
    rutile = crystal(
        ["Ti", "O"],
        basis=[(0.0, 0.0, 0.0), (0.305, 0.305, 0.0)],
        spacegroup=136,
        cellpar=[4.594, 4.594, 2.959, 90, 90, 90],
    )
    slab = surface(rutile, (1, 1, 0), layers=2, vacuum=10.0)
    slab = slab.repeat((2, 2, 1))
    slab.set_pbc([True, True, False])
    return slab


def make_au55_np() -> Atoms:
    return Octahedron("Au", 5, cutoff=2)


def make_pt4_square_2d_np() -> Atoms:
    return Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.77, 0.0, 0.0],
            [0.0, 2.77, 0.0],
            [2.77, 2.77, 0.0],
        ],
        pbc=False,
    )


def make_rubtak01_mof() -> Atoms:
    cif_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "mof_structures"
        / "RUBTAK01.cif"
    )
    atoms = ase_read(str(cif_path))
    assert isinstance(atoms, Atoms)
    atoms.set_pbc([True, True, True])
    return atoms


def make_cu111_slab() -> Atoms:
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_ru0001_slab() -> Atoms:
    slab = hcp0001("Ru", size=(3, 3, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    return slab


def make_pt211_stepped_slab() -> Atoms:
    """Ordered stepped fcc(211) Pt slab with step-edge, terrace, and trough."""
    slab = fcc211("Pt", size=(3, 3, 4), vacuum=10.0)
    slab.set_pbc([True, True, False])
    return slab


def make_pt111_vacancy_adatom_slab() -> Atoms:
    """Pt(111) 4x4x3 with one top-layer vacancy, one hollow adatom, and rattle."""
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    z_max = float(np.max(pos[:, 2]))
    top_idx = np.nonzero(pos[:, 2] > z_max - 0.5)[0]
    frac = pos @ np.linalg.inv(cell).T
    # Remove one top-layer atom near (0.25, 0.25) to create a surface vacancy.
    vac_target = np.array([0.25, 0.25])
    vac_i = int(
        top_idx[int(np.argmin(np.linalg.norm(frac[top_idx, :2] - vac_target, axis=1)))]
    )
    # Place an adatom in an fcc hollow on the opposite corner near (0.75, 0.75).
    ad_target = np.array([0.75, 0.75])
    order = np.argsort(np.linalg.norm(frac[top_idx, :2] - ad_target, axis=1))
    tri = pos[top_idx[order[:3]]]
    ad_xyz = np.array(
        [float(np.mean(tri[:, 0])), float(np.mean(tri[:, 1])), z_max + 2.26],
        dtype=float,
    )
    keep = [i for i in range(len(slab)) if i != vac_i]
    out = slab[keep]
    out += Atoms("Pt", positions=[ad_xyz])
    out.set_cell(slab.get_cell())
    out.set_pbc([True, True, False])
    out.rattle(0.08, seed=11)
    return _push_apart_close_pairs(out, min_scale=0.85)


def make_pt_ni_saa_disordered_slab() -> Atoms:
    """Disordered bimetallic Pt/Ni(111) slab with heterogeneous radii."""
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    rng = np.random.default_rng(12)
    syms = list(slab.get_chemical_symbols())
    chosen = rng.choice(len(syms), size=len(syms) // 4, replace=False)
    for i in chosen:
        syms[int(i)] = "Ni"
    slab.set_chemical_symbols(syms)
    slab.rattle(0.14, seed=12)
    return _push_apart_close_pairs(slab, min_scale=0.85)


def make_tio2_110_o_vacancy_slab() -> Atoms:
    """Rutile TiO2(110) with a bridging oxygen vacancy and mild thermal rattle."""
    slab = make_tio2_110_slab()
    pos = np.asarray(slab.get_positions(), dtype=float)
    syms = list(slab.get_chemical_symbols())
    z_max = float(np.max(pos[:, 2]))
    bridge_o = [i for i, s in enumerate(syms) if s == "O" and pos[i, 2] >= z_max - 0.25]
    assert bridge_o, "Expected bridging O atoms on rutile TiO2(110)"
    vac_i = bridge_o[0]
    out = slab[[i for i in range(len(slab)) if i != vac_i]]
    out.set_pbc([True, True, False])
    out.rattle(0.10, seed=13)
    return _push_apart_close_pairs(out, min_scale=0.85)


def make_pt_kinked_high_disorder_slab() -> Atoms:
    """Notched kinked step on Pt(111) with strong 0.22 Å thermal rattle."""
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0, periodic=True)
    slab.set_pbc([True, True, False])
    pos = np.asarray(slab.get_positions(), dtype=float)
    cell = np.asarray(slab.get_cell(), dtype=float)
    top = pos[:, 2] > float(np.max(pos[:, 2])) - 0.8
    frac = pos @ np.linalg.inv(cell).T
    remove = top & ((frac[:, 0] > 0.5) | ((frac[:, 0] > 0.25) & (frac[:, 1] > 0.5)))
    out = slab[~remove]
    out.set_pbc([True, True, False])
    out.rattle(0.22, seed=14)
    return _push_apart_close_pairs(out, min_scale=0.85)


def make_au13_np() -> Atoms:
    atoms = Icosahedron("Au", noshells=2)
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_ru55_ico_np() -> Atoms:
    atoms = Icosahedron("Ru", noshells=3, latticeconstant=2.71 * (2.0**0.5))
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_pt4_tetra_np() -> Atoms:
    """Regular Pt4 tetrahedron (d = 2.775 Å, matching tutorial Pt4)."""
    h = 0.98111066
    atoms = Atoms(
        "Pt4",
        positions=[
            [h, h, h],
            [h, -h, -h],
            [-h, h, -h],
            [-h, -h, h],
        ],
        pbc=False,
    )
    atoms.center(vacuum=8.0)
    return atoms


def make_pt7cu6_alloy_np() -> Atoms:
    atoms = Icosahedron("Pt", noshells=2)
    syms = list(atoms.get_chemical_symbols())
    for i in (1, 3, 5, 7, 9, 11):
        syms[i] = "Cu"
    atoms.set_chemical_symbols(syms)
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_au38_toct_np() -> Atoms:
    """Magic-number Au38 truncated octahedron ((111) + (100) facets)."""
    atoms = Octahedron("Au", length=4, cutoff=1)
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_pt75_marks_decahedron_np() -> Atoms:
    """75-atom Marks decahedron with five re-entrant concave grooves."""
    atoms = Decahedron("Pt", 2, 2, 1)
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_au55_amorphous_np() -> Atoms:
    """Vacancy-defected strongly rattled Au53 amorphous-like cluster."""
    atoms = Octahedron("Au", length=5, cutoff=2)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    vac1 = int(np.argmax(pos[:, 2]))
    vac2 = int(np.argmin(pos[:, 0]))
    keep = [i for i in range(len(atoms)) if i not in {vac1, vac2}]
    out = atoms[keep]
    out.rattle(0.25, seed=15)
    out = _push_apart_close_pairs(out, min_scale=0.85)
    out.center(vacuum=8.0)
    out.set_pbc([False, False, False])
    return out


def make_pt_cu_coreshell_disordered_np() -> Atoms:
    """38-atom Pt@Cu core-shell truncated octahedron with 4 surface Pt dopants."""
    atoms = Octahedron("Cu", length=4, cutoff=1)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    com = pos.mean(axis=0)
    radii = np.linalg.norm(pos - com, axis=1)
    core = np.nonzero(radii < 2.2)[0]
    shell = np.nonzero(radii >= 2.2)[0]
    syms = list(atoms.get_chemical_symbols())
    for i in core:
        syms[int(i)] = "Pt"
    # Four well-separated surface Pt dopants.
    for k in (0, 8, 16, 24):
        syms[int(shell[k])] = "Pt"
    atoms.set_chemical_symbols(syms)
    atoms.rattle(0.14, seed=16)
    atoms = _push_apart_close_pairs(atoms, min_scale=0.85)
    atoms.center(vacuum=8.0)
    atoms.set_pbc([False, False, False])
    return atoms


def make_pt19_rod_anisotropic_np() -> Atoms:
    """Elongated 20-atom fcc Pt nanorod (~2.4:1 aspect ratio) with mild rattle."""
    rod = fcc100("Pt", size=(2, 2, 5), vacuum=8.0)
    rod.set_pbc([False, False, False])
    rod.rattle(0.10, seed=17)
    rod = _push_apart_close_pairs(rod, min_scale=0.85)
    rod.center(vacuum=8.0)
    return rod


def make_tio2_nanocluster_np() -> Atoms:
    """Stoichiometric Ti6O12 oxide nanocluster cut from rutile with mild rattle."""
    rutile = crystal(
        ["Ti", "O"],
        basis=[(0.0, 0.0, 0.0), (0.305, 0.305, 0.0)],
        spacegroup=136,
        cellpar=[4.594, 4.594, 2.959, 90, 90, 90],
    )
    sup = rutile.repeat((3, 3, 3))
    pos = np.asarray(sup.get_positions(), dtype=float)
    center = pos.mean(axis=0)
    syms = list(sup.get_chemical_symbols())
    ti_idx = [i for i, s in enumerate(syms) if s == "Ti"]
    o_idx = [i for i, s in enumerate(syms) if s == "O"]
    ti_keep = sorted(ti_idx, key=lambda i: float(np.linalg.norm(pos[i] - center)))[:6]
    o_keep = sorted(
        o_idx,
        key=lambda i: (
            min(float(np.linalg.norm(pos[i] - pos[t])) for t in ti_keep)
            + 0.05 * float(np.linalg.norm(pos[i] - center))
        ),
    )[:12]
    cluster = sup[ti_keep + o_keep]
    cluster.set_pbc([False, False, False])
    cluster.rattle(0.08, seed=18)
    cluster = _push_apart_close_pairs(cluster, min_scale=0.85)
    cluster.center(vacuum=8.0)
    return cluster


def make_sio_dual_channel_porous() -> Atoms:
    """Bimodal two-channel Si-O framework: wide (~2.4 Å) + narrow (~1.0 Å) pores."""
    lx, ly, lz = 19.6, 11.4, 7.8
    wide_xy = (5.7, 5.7)
    narrow_xy = (14.9, 5.7)
    symbols: list[str] = []
    positions: list[list[float]] = []
    dirs = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    # 3 z-layers (dz = 2.6 Å) keep narrow-channel mid-layer clearance < 1.45 Å < 1.5 Å.
    for z in (1.3, 3.9, 6.5):
        # Wide channel (free radius = 3.10 - 0.66 = 2.44 Å > 1.5 Å)
        for dx, dy in dirs:
            symbols.extend(["Si", "O"])
            positions.append([wide_xy[0] + 4.72 * dx, wide_xy[1] + 4.72 * dy, z])
            positions.append([wide_xy[0] + 3.10 * dx, wide_xy[1] + 3.10 * dy, z])
        # Narrow channel (free radius = 1.65 - 0.66 = 0.99 Å; mid-layer 1.44 Å < 1.5 Å)
        for dx, dy in dirs:
            symbols.extend(["Si", "O"])
            positions.append([narrow_xy[0] + 3.27 * dx, narrow_xy[1] + 3.27 * dy, z])
            positions.append([narrow_xy[0] + 1.65 * dx, narrow_xy[1] + 1.65 * dy, z])
        # Dense filler Si walls outside both channels so only the wide channel has
        # free clearance >= 1.5 Å.
        for fx in (11.5, 14.9, 18.3):
            for fy in (0.6, 2.7, 8.7, 10.8):
                if abs(fx - narrow_xy[0]) < 2.2 and abs(fy - narrow_xy[1]) < 3.4:
                    continue
                symbols.append("Si")
                positions.append([fx, fy, z])
        for fx, fy in (
            (1.0, 1.0),
            (1.0, 10.4),
            (10.4, 1.0),
            (10.4, 10.4),
            (3.35, 0.5),
            (8.05, 0.5),
            (3.35, 10.9),
            (8.05, 10.9),
            (0.5, 3.35),
            (0.5, 8.05),
            (10.9, 3.35),
            (10.9, 8.05),
        ):
            symbols.append("Si")
            positions.append([fx, fy, z])
    return Atoms(symbols=symbols, positions=positions, cell=[lx, ly, lz], pbc=True)


def make_sio_cage_3d_porous() -> Atoms:
    """Periodic cubic Pm-3m Si20O36 3D cage with ~3.0 Å cavity and ~2.1 Å windows."""
    a = 9.8
    mid = a / 2.0
    half = 3.28  # corner Si at 1.62 and 8.18 -> periodic Si-O-Si = 3.24 Å (1.62 Å bond)
    symbols: list[str] = []
    positions: list[list[float]] = []
    coords = (mid - half, mid + half)
    # 8 corner Si atoms
    for x in coords:
        for y in coords:
            for z in coords:
                symbols.append("Si")
                positions.append([x, y, z])
    # 12 cube edges: O - Si - O along each edge (Si-O = 1.64 Å)
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for c1 in coords:
            for c2 in coords:
                for frac, elem in ((0.25, "O"), (0.50, "Si"), (0.75, "O")):
                    pt = [0.0, 0.0, 0.0]
                    pt[other[0]] = c1
                    pt[other[1]] = c2
                    pt[axis] = (mid - half) + frac * (2.0 * half)
                    symbols.append(elem)
                    positions.append(pt)
    # 12 periodic boundary-bridging O atoms at 0.0 along each axis (Si-O = 1.62 Å)
    for axis in range(3):
        other = [k for k in range(3) if k != axis]
        for c1 in coords:
            for c2 in coords:
                pt = [0.0, 0.0, 0.0]
                pt[other[0]] = c1
                pt[other[1]] = c2
                pt[axis] = 0.0
                symbols.append("O")
                positions.append(pt)
    return Atoms(symbols=symbols, positions=positions, cell=[a, a, a], pbc=True)


def make_sio_cage_disordered_defect_porous() -> Atoms:
    """3D Si-O cage with one missing edge strut and 0.16 Å thermal disorder."""
    atoms = make_sio_cage_3d_porous()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    # Remove one full edge strut (O-Si-O) at y=1.62, z=1.62, x in (2.5, 7.3).
    strut = (
        (np.abs(pos[:, 1] - 1.62) < 0.1)
        & (np.abs(pos[:, 2] - 1.62) < 0.1)
        & (pos[:, 0] > 2.5)
        & (pos[:, 0] < 7.3)
    )
    out = atoms[~strut]
    out.rattle(0.16, seed=19)
    return _push_apart_close_pairs(out, min_scale=0.85)


def make_pillared_slit_pore_porous() -> Atoms:
    """Two parallel graphene sheets separated by a 7.0 Å pillared slit pore."""
    sheet = graphene(formula="C2", a=2.46, size=(3, 3, 1), vacuum=5.0)
    xy = np.asarray(sheet.get_positions(), dtype=float)[:, :2]
    cell = np.asarray(sheet.get_cell(), dtype=float).copy()
    # Open slit pore between z=1.7 and z=8.7 (7.0 Å), closed graphite back-gap (3.4 Å).
    cell[2] = [0.0, 0.0, 10.4]
    z_bot, z_top = 1.7, 8.7
    positions: list[list[float]] = []
    for p in xy:
        positions.append([float(p[0]), float(p[1]), z_bot])
    for p in xy:
        positions.append([float(p[0]), float(p[1]), z_top])
    # Vertical carbon pillar spanning the 7.0 Å slit at sheet atom 0.
    px, py = float(xy[0, 0]), float(xy[0, 1])
    for z in (3.1, 4.5, 5.9, 7.3):
        positions.append([px, py, z])
    return Atoms(
        symbols=["C"] * len(positions), positions=positions, cell=cell, pbc=True
    )


def make_amorphous_porous_sponge_porous() -> Atoms:
    """Disordered P1 amorphous Si-O porous sponge carved from the 3D cage."""
    atoms = make_sio_cage_3d_porous()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    # Remove two non-equivalent edge struts + two boundary O atoms to break symmetry.
    strut1 = (
        (np.abs(pos[:, 1] - 1.62) < 0.1)
        & (np.abs(pos[:, 2] - 1.62) < 0.1)
        & (pos[:, 0] > 2.5)
        & (pos[:, 0] < 7.3)
    )
    strut2 = (
        (np.abs(pos[:, 0] - 8.18) < 0.1)
        & (np.abs(pos[:, 2] - 8.18) < 0.1)
        & (pos[:, 1] > 2.5)
        & (pos[:, 1] < 7.3)
    )
    out = atoms[~(strut1 | strut2)]
    out.rattle(0.24, seed=20)
    return _push_apart_close_pairs(out, min_scale=0.82)


def make_sio2_zeolite_al_disordered_porous() -> Atoms:
    """Al-doped thermally disordered MFI zeolite (H-ZSM-5-like, 288 atoms)."""
    atoms = make_porous_framework()
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    syms = list(atoms.get_chemical_symbols())
    si_idx = [i for i, s in enumerate(syms) if s == "Si"]
    # Pick 4 well-separated Si sites (>= 5 Å apart, avoiding Al-O-Al).
    rng = np.random.default_rng(21)
    order = rng.permutation(si_idx)
    picked: list[int] = []
    for idx in order:
        if all(
            float(
                np.linalg.norm(
                    mic_delta(pos[int(idx)] - pos[p], cell, pbc=(True, True, True))
                )
            )
            >= 5.0
            for p in picked
        ):
            picked.append(int(idx))
            if len(picked) == 4:
                break
    for idx in picked:
        syms[idx] = "Al"
    atoms.set_chemical_symbols(syms)
    atoms.rattle(0.12, seed=21)
    return _push_apart_close_pairs(atoms, min_scale=0.80)


def make_rubtak01_mof_disordered_porous() -> Atoms:
    """Thermally disordered RUBTAK01 MOF (440 atoms, broken crystal symmetry)."""
    atoms = make_rubtak01_mof()
    atoms.rattle(0.10, seed=22)
    return _push_apart_close_pairs(atoms, min_scale=0.80)


BASELINE_AUDIT_SYSTEMS: tuple[SiteSystem, ...] = (
    # Slabs (13: 8 ordered, 5 disordered/defected)
    SiteSystem("pt111_slab", "slab", "regular", make_regular_slab),
    SiteSystem("pt100_slab", "slab", "regular", make_pt100_slab),
    SiteSystem("pt110_slab", "slab", "regular", make_pt110_slab),
    SiteSystem("cu111_slab", "slab", "regular", make_cu111_slab),
    SiteSystem("fe100_bcc_slab", "slab", "regular", make_fe100_slab),
    SiteSystem("ru0001_hcp_slab", "slab", "regular", make_ru0001_slab),
    SiteSystem("tio2_110_oxide_slab", "slab", "regular", make_tio2_110_slab),
    SiteSystem("pt211_stepped_slab", "slab", "regular", make_pt211_stepped_slab),
    SiteSystem(
        "pt_disordered_stepped_slab", "slab", "disordered", make_disordered_slab
    ),
    SiteSystem(
        "pt111_vacancy_adatom_slab",
        "slab",
        "disordered",
        make_pt111_vacancy_adatom_slab,
    ),
    SiteSystem(
        "pt_ni_saa_disordered_slab",
        "slab",
        "disordered",
        make_pt_ni_saa_disordered_slab,
    ),
    SiteSystem(
        "tio2_110_o_vacancy_slab",
        "slab",
        "disordered",
        make_tio2_110_o_vacancy_slab,
    ),
    SiteSystem(
        "pt_kinked_high_disorder_slab",
        "slab",
        "disordered",
        make_pt_kinked_high_disorder_slab,
    ),
    # Nanoparticles (13: 8 ordered, 5 disordered/anisotropic/oxide)
    SiteSystem("au13_np", "nanoparticle", "regular", make_au13_np),
    SiteSystem(
        "au13_dented_np", "nanoparticle", "disordered", make_disordered_nanoparticle
    ),
    SiteSystem("au55_np", "nanoparticle", "regular", make_au55_np),
    SiteSystem("ru55_ico_np", "nanoparticle", "regular", make_ru55_ico_np),
    SiteSystem("pt4_tetra_np", "nanoparticle", "regular", make_pt4_tetra_np),
    SiteSystem("pt4_square_2d_np", "nanoparticle", "regular", make_pt4_square_2d_np),
    SiteSystem("pt7cu6_alloy_np", "nanoparticle", "regular", make_pt7cu6_alloy_np),
    SiteSystem("au38_toct_np", "nanoparticle", "regular", make_au38_toct_np),
    SiteSystem(
        "pt75_marks_decahedron_np",
        "nanoparticle",
        "regular",
        make_pt75_marks_decahedron_np,
    ),
    SiteSystem(
        "au55_amorphous_np", "nanoparticle", "disordered", make_au55_amorphous_np
    ),
    SiteSystem(
        "pt_cu_coreshell_disordered_np",
        "nanoparticle",
        "disordered",
        make_pt_cu_coreshell_disordered_np,
    ),
    SiteSystem(
        "pt19_rod_anisotropic_np",
        "nanoparticle",
        "disordered",
        make_pt19_rod_anisotropic_np,
    ),
    SiteSystem(
        "tio2_nanocluster_np", "nanoparticle", "disordered", make_tio2_nanocluster_np
    ),
    # Porous frameworks (11: 5 ordered, 6 disordered/defected)
    SiteSystem(
        "sio_channel_porous",
        "porous",
        "regular",
        make_sio_channel,
        channel_axis_xy=_CHANNEL_AXIS_XY,
        free_radius=_CHANNEL_FREE_RADIUS,
    ),
    SiteSystem(
        "sio_channel_disordered_porous",
        "porous",
        "disordered",
        make_disordered_sio_channel,
        channel_axis_xy=_CHANNEL_AXIS_XY,
        free_radius=_CHANNEL_FREE_RADIUS,
    ),
    SiteSystem(
        "sio_dual_channel_porous",
        "porous",
        "regular",
        make_sio_dual_channel_porous,
    ),
    SiteSystem("sio_cage_3d_porous", "porous", "regular", make_sio_cage_3d_porous),
    SiteSystem(
        "sio_cage_disordered_defect_porous",
        "porous",
        "disordered",
        make_sio_cage_disordered_defect_porous,
    ),
    SiteSystem(
        "pillared_slit_pore_porous",
        "porous",
        "regular",
        make_pillared_slit_pore_porous,
    ),
    SiteSystem(
        "amorphous_porous_sponge_porous",
        "porous",
        "disordered",
        make_amorphous_porous_sponge_porous,
    ),
    SiteSystem(
        "sio2_zeolite_porous",
        "porous",
        "regular",
        make_porous_framework,
        slow=True,
    ),
    SiteSystem(
        "sio2_zeolite_al_disordered_porous",
        "porous",
        "disordered",
        make_sio2_zeolite_al_disordered_porous,
        slow=True,
    ),
    SiteSystem(
        "rubtak01_mof_porous",
        "porous",
        "regular",
        make_rubtak01_mof,
        slow=True,
    ),
    SiteSystem(
        "rubtak01_mof_disordered_porous",
        "porous",
        "disordered",
        make_rubtak01_mof_disordered_porous,
        slow=True,
    ),
)


SITE_SYSTEMS: tuple[SiteSystem, ...] = (
    SiteSystem("slab_regular", "slab", "regular", make_regular_slab),
    SiteSystem("slab_disordered", "slab", "disordered", make_disordered_slab),
    SiteSystem("np_regular", "nanoparticle", "regular", make_nanoparticle),
    SiteSystem(
        "np_disordered", "nanoparticle", "disordered", make_disordered_nanoparticle
    ),
    SiteSystem(
        "porous_channel",
        "porous",
        "regular",
        make_sio_channel,
        channel_axis_xy=_CHANNEL_AXIS_XY,
        free_radius=_CHANNEL_FREE_RADIUS,
    ),
    SiteSystem(
        "porous_channel_disordered",
        "porous",
        "disordered",
        make_disordered_sio_channel,
        channel_axis_xy=_CHANNEL_AXIS_XY,
        free_radius=_CHANNEL_FREE_RADIUS,
    ),
    SiteSystem("porous_sio2", "porous", "regular", make_porous_framework, slow=True),
)


def catalog_physics_cases() -> list[tuple[SiteSystem, str]]:
    return [
        (system, plugin)
        for system in SITE_SYSTEMS
        for plugin in ("auto",)
        + tuple(
            sorted(
                p
                for p, mats in PLUGIN_ALLOWED_MATERIALS.items()
                if system.material_type in mats
            )
        )
    ]
