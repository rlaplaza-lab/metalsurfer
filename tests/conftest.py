"""Shared fixtures for metalsurfer test suites."""

import contextlib
import functools
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.io import read

from metalsurfer import _logging as _ms_logging
from metalsurfer._geom_pbc import minimum_image_cartesian_delta
from metalsurfer.models import PlacementDescriptor, PlacementSpec, ScreeningResult
from metalsurfer.placement.dissociative import _DISSOCIATIVE_PAIR_CACHE
from metalsurfer.placement.geometry import _SHELL_GRAPH_CACHE
from metalsurfer.placement.site_context import (
    _LIGAND_CONTEXT_CACHE,
    _SITE_CONTEXT_CACHE,
)
from metalsurfer.surface_prep import Substrate, apply_surface_constraints

from . import _session_flags

# Set by scripts/run_gpu_tests.sh so CUDA workers use spawn.
if os.environ.get("METALSURFER_MP_SPAWN") == "1":
    with contextlib.suppress(RuntimeError):
        multiprocessing.set_start_method("spawn", force=True)

# Energy-identity tolerances: stub arithmetic vs MLIP noise.
# The E_ads identity (e_adslab - e_slab - e_adsorbate) is evaluated by the
# pipeline from exactly the floats stored on the result, so re-evaluating it
# in tests is bitwise identical; 1e-9 already leaves generous headroom even
# if upstream ever recomputes energies before storage.
E_ADS_IDENTITY_TOL = 1e-9
E_ADS_MLIP_TOL = 1e-6


def assert_energy_identity(
    result,
    *,
    expected_n: float = 1.0,
    tol: float = E_ADS_IDENTITY_TOL,
    expected_slab: float | None = None,
    expected_adsorbate: float | None = None,
    check_atoms_energy: bool = True,
) -> None:
    """Verify stored E_ads identity plus optional external reference & live calculator energies."""
    if expected_slab is not None:
        assert result.energy_slab == pytest.approx(expected_slab, abs=tol)
    if expected_adsorbate is not None:
        assert result.energy_adsorbate == pytest.approx(expected_adsorbate, abs=tol)
    if check_atoms_energy and getattr(result, "atoms", None) is not None:
        calc = getattr(result.atoms, "calc", None)
        if calc is not None:
            assert float(result.atoms.get_potential_energy()) == pytest.approx(
                result.energy_adslab, abs=tol
            )
    residual = result.energy_adslab - result.energy_slab - result.energy_adsorbate
    assert residual == pytest.approx(result.energy_adsorption * expected_n, abs=tol)


# Shared TorchSim autobatch settings for GPU e2e modules.
GPU_AUTOBATCH = {
    "autobatcher_max_memory_padding": 0.8,
    "autobatcher_max_memory_scaler": 500,
    "autobatcher_max_atoms_to_try": 5000,
}


def _profile_matches(compiled: Any, profile: frozenset[str]) -> bool:
    def _matcher(ident: str, **_kw: str | int | bool | None) -> bool:
        return ident in profile

    return bool(compiled.evaluate(_matcher))


def _markexpr_can_select_mlip(expr: str) -> bool:
    """Return True when pytest ``-m`` *expr* can match an ``mlip``/``gpu`` test."""
    from _pytest.mark.expression import Expression

    try:
        compiled = Expression.compile(expr)
    except Exception:
        return True
    mlip_profiles = (
        frozenset({"mlip", "cpu"}),
        frozenset({"mlip", "cpu", "hf_model"}),
        frozenset({"mlip", "gpu"}),
        frozenset({"mlip", "gpu", "gpu_smoke"}),
    )
    return any(_profile_matches(compiled, profile) for profile in mlip_profiles)


def pytest_configure(config: pytest.Config) -> None:
    clear_placement_caches()
    expr = (getattr(config.option, "markexpr", None) or "").strip()
    if not expr:
        _session_flags.mlip_probe_enabled = True
        return
    _session_flags.mlip_probe_enabled = _markexpr_can_select_mlip(expr)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Tag every test with quick/cpu, gpu, or isolated dependency_behavior."""
    for item in items:
        is_dep = item.get_closest_marker("dependency_behavior") is not None
        is_gpu = item.get_closest_marker("gpu") is not None
        if not is_gpu and not is_dep:
            item.add_marker(pytest.mark.cpu)
            if not (item.get_closest_marker("mlip") or item.get_closest_marker("slow")):
                item.add_marker(pytest.mark.quick)

        has_cpu = item.get_closest_marker("cpu") is not None
        tier_count = int(has_cpu) + int(is_gpu) + int(is_dep)
        if tier_count != 1:
            raise pytest.UsageError(
                f"{item.nodeid}: must have exactly one of cpu, gpu, or "
                "dependency_behavior"
            )
        if item.get_closest_marker("quick") and (is_gpu or is_dep):
            raise pytest.UsageError(
                f"{item.nodeid}: quick tests cannot be gpu or dependency_behavior"
            )
        if is_gpu and not item.get_closest_marker("mlip"):
            raise pytest.UsageError(f"{item.nodeid}: gpu tests must be mlip")


def clear_placement_caches() -> None:
    """Caches hand back live objects, so each test starts and ends empty."""
    _SITE_CONTEXT_CACHE.clear()
    _LIGAND_CONTEXT_CACHE.clear()
    _DISSOCIATIVE_PAIR_CACHE.clear()
    _SHELL_GRAPH_CACHE.clear()
    with _ms_logging._warned_once_lock:
        _ms_logging._warned_once.clear()
    opt_mod = sys.modules.get("metalsurfer.optimization._optimize")
    if opt_mod is not None:
        with opt_mod._CACHE_LOCK:
            opt_mod._SCALER_CACHE.clear()
            opt_mod._BACKOFF_SCALER_CAPS.clear()
            for fin in opt_mod._MODEL_FINALIZERS.values():
                fin.detach()
            opt_mod._MODEL_FINALIZERS.clear()


@pytest.fixture(autouse=True)
def _reset_placement_caches():
    yield
    clear_placement_caches()


def _clear_cuda_for_gpu_test() -> None:
    """Evict TorchSim autobatchers and release CUDA allocations between GPU tests."""
    try:
        from metalsurfer.optimization import clear_autobatcher_cache

        clear_autobatcher_cache(drain_cuda=True)
    except (ImportError, RuntimeError):
        pass


@pytest.fixture(autouse=True)
def _release_cuda_after_gpu_test(request):
    """Free GPU memory before and after @pytest.mark.gpu tests to reduce OOM skips."""
    if request.node.get_closest_marker("gpu"):
        _clear_cuda_for_gpu_test()
    yield
    if request.node.get_closest_marker("gpu"):
        _clear_cuda_for_gpu_test()


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run a test in an isolated temporary working directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def water_conformers() -> list[Atoms]:
    """Return canonical single-water conformer list used in placement tests."""
    return [make_water()]


def assert_paths_exist(base: Path, relpaths: list[str]) -> None:
    """Assert all relative paths exist under *base*."""
    missing = [p for p in relpaths if not (base / p).exists()]
    assert not missing, f"Missing paths: {missing}"


# ---------------------------------------------------------------------------
# saturation / screening test doubles
# ---------------------------------------------------------------------------


class DummyReferenceEnergies:
    """Minimal reference energies object for screening/saturation mocks."""

    def __init__(
        self,
        molecule_energies: dict[str, float] | None = None,
        *,
        constant_energy: float | None = None,
        slab_energy: float = -100.0,
        conformer_packs: dict | None = None,
    ) -> None:
        self.molecule_energies = dict(molecule_energies or {})
        self._constant_energy = constant_energy
        self.slab_energy = float(slab_energy)
        self.conformer_packs = dict(conformer_packs or {})

    def get_molecule_energy(self, mol: str) -> float:
        if self._constant_energy is not None:
            return float(self._constant_energy)
        return self.molecule_energies[mol]

    def get_conformer_pack(self, mol: str):
        return self.conformer_packs.get(mol)


# ---------------------------------------------------------------------------
# slab builders
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _slab_template(
    nx: int,
    ny: int,
    n_layers: int,
    spacing: float,
    symbol: str,
) -> Atoms:
    a = 2.7
    positions = []
    for lz in range(n_layers):
        for ix in range(nx):
            for iy in range(ny):
                x = ix * a + (lz % 2) * a / 2
                y = iy * a + (lz % 2) * a / 2
                z = lz * spacing
                positions.append([x, y, z])
    atoms = Atoms(
        symbols=[symbol] * len(positions),
        positions=positions,
        cell=[nx * a, ny * a, max(18.0, n_layers * spacing + 15.0)],
        pbc=[True, True, False],
    )
    return apply_surface_constraints(atoms, material_type="slab")


def make_slab(
    nx: int = 4,
    ny: int = 4,
    n_layers: int = 3,
    spacing: float = 2.7,
    symbol: str = "Ru",
) -> Atoms:
    """Build a campaign-ready FCC(111)-like slab with constraints attached."""
    return _slab_template(nx, ny, n_layers, spacing, symbol).copy()


def make_substrate(
    slab: Atoms | None = None,
    material_type: str = "slab",
    **kwargs: Any,
) -> Substrate:
    """Wrap *slab* (default :func:`make_slab`) in a :class:`Substrate`."""
    return Substrate(
        make_slab() if slab is None else slab,
        material_type=material_type,
        **kwargs,
    )


def make_slab_with_two_waters(
    separated: bool = True,
    *,
    slab: Atoms | None = None,
) -> tuple[Atoms, Atoms, Atoms]:
    """Return ``(bare_slab, slab_plus_one_water, two_water_structure)``."""
    bare = make_slab() if slab is None else slab
    first = place_molecule_on_slab(
        bare, make_water(), z_offset=3.0, x_shift=2.0, y_shift=2.0
    )
    if separated:
        second = place_adsorbate_above_slab(
            bare, make_water(), z_offset=3.0, x_shift=7.0, y_shift=2.0
        )
    else:
        anchor = np.mean(first.get_positions()[len(bare) :], axis=0)
        second = place_adsorbate_above_slab(
            bare,
            make_water(),
            z_offset=3.0,
            x_shift=float(anchor[0]) + 1.2,
            y_shift=float(anchor[1]),
        )
    combined = first + second
    combined.set_cell(bare.get_cell())
    combined.set_pbc(bare.get_pbc())
    return bare, first, combined


# ---------------------------------------------------------------------------
# molecule builders
# ---------------------------------------------------------------------------


def make_water() -> Atoms:
    return Atoms(
        "OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.24],
            [-0.24, 0.93, 0.24],
        ],
    )


def make_h2() -> Atoms:
    """Canonical H–H = 0.74 Å molecule for placement / dissociative tests."""
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])


def make_ethanol() -> Atoms:
    """Hardcoded C2H6O with O last (index 8); used by placement/pose tests."""
    return Atoms(
        "C2H6O",
        positions=[
            [0.0, 0.0, 0.0],
            [1.54, 0.0, 0.0],
            [-0.5, 0.89, 0.0],
            [-0.5, -0.89, 0.0],
            [0.0, 0.0, -1.09],
            [2.04, 0.89, 0.0],
            [2.04, -0.89, 0.0],
            [1.54, 0.0, 1.09],
            [2.54, 0.0, -0.5],
        ],
    )


def make_ethanol_ccoh6() -> Atoms:
    """C2H5OH with covalent-radii geometry (O at index 2) for bond-count filter tests.

    Distinct from :func:`make_ethanol` (``C2H6O``, O last): filters assert
    connectivity by atom index / bond counts, so radii-based geometry is required.
    """
    r_cc = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["C"]]
    r_co = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["O"]]
    r_ch = covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["H"]]
    r_oh = covalent_radii[atomic_numbers["O"]] + covalent_radii[atomic_numbers["H"]]
    return Atoms(
        "CCOH6",
        positions=[
            [0.0, 0.0, 0.0],
            [r_cc, 0.0, 0.0],
            [r_cc + r_co, 0.0, 0.0],
            [r_cc + r_co + r_oh, 0.0, 0.0],
            [-r_ch * 0.33, r_ch * 0.94, 0.0],
            [-r_ch * 0.33, -r_ch * 0.47, r_ch * 0.82],
            [-r_ch * 0.33, -r_ch * 0.47, -r_ch * 0.82],
            [r_cc + r_ch * 0.33, r_ch * 0.94, 0.0],
            [r_cc + r_ch * 0.33, -r_ch * 0.94, 0.0],
        ],
    )


# ---------------------------------------------------------------------------
# placement descriptor helper
# ---------------------------------------------------------------------------


def make_placement_descriptor(
    placement_id: int = 0,
    conformer_index: int = 0,
    orientation_type: str = "round",
    site_type: str | None = "atop",
    x: float = 0.0,
    y: float = 0.0,
    z_offset: float = 2.5,
    shape: str = "round",
    **kwargs: Any,
) -> PlacementDescriptor:
    """Minimal PlacementDescriptor for tests. Override any field via kwargs."""
    defaults: dict[str, Any] = {
        "conformer_index": conformer_index,
        "orientation_type": orientation_type,
        "face_flip": False,
        "en_atom_index": None,
        "site_index": placement_id if site_type else -1,
        "site_type": site_type,
        "tilt_deg": 0.0,
        "azimuth_deg": 0.0,
        "azimuth_in_plane_deg": 0.0,
        "z_fraction": 0.5,
        "placement_index": placement_id,
        "x": x,
        "y": y,
        "z_offset": z_offset,
        "x_abs": x,
        "y_abs": y,
        "surface_ref_z_abs": 0.0,
        "z_abs": z_offset,
        "shape": shape,
        "slab_indices": None,
        "quat_w": 1.0,
        "quat_x": 0.0,
        "quat_y": 0.0,
        "quat_z": 0.0,
    }
    defaults.update(kwargs)
    return PlacementDescriptor(**defaults)


def make_placement_spec(
    placement_index: int = 0,
    *,
    site_index: int | None = None,
    site_type: str = "atop",
    orientation_type: str = "round",
    conformer_index: int = 0,
    **kwargs: Any,
) -> PlacementSpec:
    """Build a compact PlacementSpec with sensible defaults."""
    defaults: dict[str, Any] = {
        "conformer_index": conformer_index,
        "orientation_type": orientation_type,
        "face_flip": False,
        "en_atom_index": None,
        "site_index": placement_index if site_index is None else site_index,
        "site_type": site_type,
        "tilt_deg": 0.0,
        "azimuth_deg": 0.0,
        "azimuth_in_plane_deg": 0.0,
        "z_fraction": 0.5,
        "placement_index": placement_index,
    }
    defaults.update(kwargs)
    return PlacementSpec(**defaults)


@functools.lru_cache(maxsize=1)
def _default_screening_atoms_template() -> tuple[Atoms, int]:
    slab = make_slab()
    return place_molecule_on_slab(slab, make_water()), len(slab)


def make_screening_result(
    molecule: str = "water",
    placement_id: int = 0,
    energy_adsorption: float = -1.0,
    energy_slab: float = -200.0,
    energy_adsorbate: float = -10.0,
    atoms: Atoms | None = None,
    slab_size: int | None = None,
    distance: float = 2.5,
    placement_descriptor: PlacementDescriptor | None = None,
    **kwargs: Any,
) -> ScreeningResult:
    """Build a compact ScreeningResult. ``slab_size`` is required with ``atoms``."""
    if atoms is None:
        tmpl_atoms, tmpl_slab_len = _default_screening_atoms_template()
        result_atoms = tmpl_atoms.copy()
        result_slab_size = tmpl_slab_len if slab_size is None else slab_size
    else:
        if slab_size is None:
            raise ValueError("slab_size is required when atoms is provided")
        result_atoms = atoms
        result_slab_size = slab_size
    descriptor = (
        placement_descriptor
        if placement_descriptor is not None
        else make_placement_descriptor(placement_id=placement_id)
    )
    defaults: dict[str, Any] = {
        "molecule": molecule,
        "placement_id": placement_id,
        "energy_adslab": energy_slab + energy_adsorbate + energy_adsorption,
        "energy_slab": energy_slab,
        "energy_adsorbate": energy_adsorbate,
        "energy_adsorption": energy_adsorption,
        "atoms": result_atoms,
        "slab_size": result_slab_size,
        "distance": distance,
        "placement_descriptor": descriptor,
    }
    defaults.update(kwargs)
    return ScreeningResult(**defaults)


# ---------------------------------------------------------------------------
# placement helpers
# ---------------------------------------------------------------------------


def place_molecule_on_slab(
    slab: Atoms,
    mol: Atoms,
    z_offset: float = 3.0,
    x_shift: float = 5.0,
    y_shift: float = 5.0,
) -> Atoms:
    """Place *mol* above *slab* and return combined system."""
    adsorbate = place_adsorbate_above_slab(
        slab, mol, z_offset=z_offset, x_shift=x_shift, y_shift=y_shift
    )
    combined = slab + adsorbate
    combined.set_cell(slab.get_cell())
    combined.set_pbc(slab.get_pbc())
    return combined


def place_adsorbate_above_slab(
    slab: Atoms,
    mol: Atoms,
    z_offset: float = 3.0,
    x_shift: float = 5.0,
    y_shift: float = 5.0,
) -> Atoms:
    """Return adsorbate-only atoms centered above the slab surface."""
    slab_z = float(np.max(slab.get_positions()[:, 2]))
    mol = mol.copy()
    pos = mol.get_positions().copy()
    pos -= np.mean(pos, axis=0)
    pos[:, 0] += x_shift
    pos[:, 1] += y_shift
    pos[:, 2] += slab_z + z_offset
    mol.set_positions(pos)
    mol.set_cell(slab.get_cell())
    mol.set_pbc(slab.get_pbc())
    return mol


class StubCalculator:
    """Configurable lightweight ASE calculator stub for unit tests."""

    def __init__(
        self,
        *,
        energy: float = -10.0,
        energy_fn=None,
        forces_fn=None,
        stress: np.ndarray | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        self.energy = float(energy)
        self.energy_fn = energy_fn
        self.forces_fn = forces_fn
        self.stress = stress
        self.fail_exc = fail_exc
        self.calls: int = 0
        self.results: dict[str, object] = {}

    def get_potential_energy(self, atoms=None, **_kwargs) -> float:
        self.calls += 1
        if self.fail_exc is not None:
            raise self.fail_exc
        return float(
            self.energy_fn(atoms) if self.energy_fn is not None else self.energy
        )

    def get_forces(self, atoms=None, **_kwargs) -> np.ndarray:
        if self.fail_exc is not None:
            raise self.fail_exc
        if self.forces_fn is not None:
            return np.asarray(self.forces_fn(atoms), dtype=float)
        n = len(atoms) if atoms is not None else 0
        return np.zeros((n, 3), dtype=float)

    def check_state(self, _atoms=None) -> list[str]:
        return []

    def get_stress(self, atoms=None, **_kwargs) -> np.ndarray:
        _ = atoms
        return (
            np.asarray(self.stress, dtype=float)
            if self.stress is not None
            else np.zeros(6, dtype=float)
        )


def mock_calculator(*, energy: float, n_atoms: int) -> MagicMock:
    """Stub ASE calculator returning fixed energy and zero forces."""
    calc = MagicMock()
    calc.get_potential_energy.return_value = float(energy)
    calc.get_forces.return_value = np.zeros((n_atoms, 3), dtype=float)
    return calc


def mic_delta(
    dvec: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool] | None = None,
) -> np.ndarray:
    """Apply the production minimum-image convention to a displacement."""
    flags = np.ones(3, dtype=bool) if pbc is None else np.asarray(pbc, dtype=bool)
    return minimum_image_cartesian_delta(np.asarray(dvec, dtype=float), cell, flags)


def pair_distance(
    pos_i: np.ndarray,
    pos_j: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | list[bool] | None = None,
) -> float:
    """Euclidean distance between two positions, optionally under MIC."""
    d = np.asarray(pos_j, dtype=float) - np.asarray(pos_i, dtype=float)
    if cell is not None:
        d = mic_delta(d, cell, pbc=pbc)
    return float(np.linalg.norm(d))


def adsorbate_symbol_pair_distance(
    atoms: Atoms,
    slab_size: int,
    symbol: str,
) -> float:
    """MIC distance between the two adsorbate atoms of the given symbol."""
    ads = atoms[slab_size:]
    indices = [i for i, s in enumerate(ads.get_chemical_symbols()) if s == symbol]
    if len(indices) != 2:
        return float("nan")
    pos = ads.get_positions()
    return pair_distance(
        pos[indices[0]],
        pos[indices[1]],
        cell=atoms.get_cell() if np.any(atoms.get_pbc()) else None,
        pbc=atoms.get_pbc(),
    )


def assert_no_intramolecular_clashes(adsorbate: Atoms, slab: Atoms) -> None:
    """Reject pairs closer than 0.55 × covalent radii sum (MIC when PBC)."""
    pos = adsorbate.get_positions()
    syms = adsorbate.get_chemical_symbols()
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc = list(slab.get_pbc())
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            dvec = mic_delta(pos[j] - pos[i], cell, pbc=pbc)
            d = float(np.linalg.norm(dvec))
            r_sum = float(covalent_radii[atomic_numbers[syms[i]]]) + float(
                covalent_radii[atomic_numbers[syms[j]]]
            )
            assert d > 0.55 * r_sum, (
                f"intramolecular clash {syms[i]}-{syms[j]} at {d:.3f} Å "
                f"(0.55×covalent sum={0.55 * r_sum:.3f})"
            )


def assert_water_oh_hh_geometry(
    ads: Atoms,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | list[bool] | None = None,
    oh_range: tuple[float, float] = (0.90, 1.15),
    hh_range: tuple[float, float] = (1.30, 1.80),
) -> None:
    """Assert intact-water O–H and H–H distances (shared by CI and GPU water tests)."""
    syms = ads.get_chemical_symbols()
    o_idx = syms.index("O")
    h_idx = [i for i, s in enumerate(syms) if s == "H"]
    assert len(h_idx) == 2
    pos = ads.get_positions()
    oh1 = pair_distance(pos[o_idx], pos[h_idx[0]], cell=cell, pbc=pbc)
    oh2 = pair_distance(pos[o_idx], pos[h_idx[1]], cell=cell, pbc=pbc)
    hh = pair_distance(pos[h_idx[0]], pos[h_idx[1]], cell=cell, pbc=pbc)
    assert oh_range[0] <= oh1 <= oh_range[1], f"O–H bond out of range: {oh1:.3f} Å"
    assert oh_range[0] <= oh2 <= oh_range[1], f"O–H bond out of range: {oh2:.3f} Å"
    assert hh_range[0] <= hh <= hh_range[1], (
        f"H–H distance out of range for intact water: {hh:.3f} Å"
    )


def assert_lines_contain(text: str, expected_lines: list[str]) -> None:
    """Assert that every expected line appears in *text*.

    Keeps output-format tests focused on semantic lines and avoids brittle
    punctuation/order coupling for unrelated lines.
    """
    lines = set(text.splitlines())
    missing = [line for line in expected_lines if line not in lines]
    assert not missing, f"Missing lines: {missing}\n---\n{text}"


# ---------------------------------------------------------------------------
# nanoparticle / porous material builders
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _nanoparticle_template() -> Atoms:
    phi = (1 + np.sqrt(5)) / 2
    d = 2.88 / np.sqrt(1 + phi**2)
    verts = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([0, s1 * d, s2 * phi * d])
            verts.append([s1 * d, s2 * phi * d, 0])
            verts.append([s2 * phi * d, 0, s1 * d])
    positions = [[0.0, 0.0, 0.0]] + verts
    atoms = Atoms("Au13", positions=positions)
    atoms.set_cell([25, 25, 25])
    atoms.set_pbc([False, False, False])
    return atoms


def make_nanoparticle() -> Atoms:
    """Au₁₃ icosahedral cluster (no PBC)."""
    return _nanoparticle_template().copy()


@functools.lru_cache(maxsize=1)
def _porous_framework_template() -> Atoms:
    cif_path = Path(__file__).parent / "test_files" / "SiO2.cif"
    loaded = read(str(cif_path))
    assert isinstance(loaded, Atoms)
    return loaded


def make_porous_framework() -> Atoms:
    """Load SiO₂ porous framework from bundled CIF (mp-1195265, Pnma)."""
    return _porous_framework_template().copy()


# ---------------------------------------------------------------------------
# Shared test registries & campaign monkeypatch helpers
# ---------------------------------------------------------------------------

STALE_CONFIG_KEYS: tuple[str, ...] = (
    "total_budget",
    "contact_distance_threshold",
    "optimize_isolated_sequentially",
    "saturation_autobatcher_reuse",
    "saturation_autobatcher_reuse_growth_atoms",
    "saturation_autobatcher_reuse_growth_fraction",
    "placement_z_range",
    "placement_z_scale_by_covalent_radius",
    "stage1_steps",
    "stage2_steps",
    "voronoi_probe_radius",
    "voronoi_max_site_distance",
    "voronoi_site_enrichment",
    "voronoi_auto_widen",
    "site_classification_method",
    "planar_z_variance_threshold",
    "adaptive_grid_spacing",
    "adaptive_grid_refine_levels",
    "adaptive_grid_nms_framework_scale",
)


def patch_saturation_campaign(
    monkeypatch: pytest.MonkeyPatch,
    *,
    screening_fn,
    save_fn=None,
) -> None:
    """Monkeypatch saturation campaign screening, directory setup, and saving."""
    monkeypatch.setattr(
        "metalsurfer.campaigns.run_saturation_screening",
        screening_fn,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.setup_directories",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        "metalsurfer.campaigns.save_saturation_results",
        save_fn if save_fn is not None else (lambda *_a, **_k: None),
    )
