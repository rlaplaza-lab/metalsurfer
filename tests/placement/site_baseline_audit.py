"""Site-enumeration golden-baseline audit engine and CLI.

Run as a script to inspect all 37 benchmark substrates (slabs, nanoparticles,
and porous frameworks) against ``tests/data/site_baselines.json``::

    PYTHONPATH=. python tests/placement/site_baseline_audit.py
    PYTHONPATH=. python tests/placement/site_baseline_audit.py --quick-only
    PYTHONPATH=. python tests/placement/site_baseline_audit.py --update
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from scipy.spatial import ConvexHull, QhullError

from metalsurfer._numeric_defaults import DEFAULT_SITE_VOID_MIN_CLEARANCE
from metalsurfer.placement._material import material_aware_pbc
from metalsurfer.placement.geometry import framework_radii_from_symbols
from metalsurfer.placement.site_coords import (
    batch_clearances,
    mic_support_positions,
    periodic_accessibility_tree,
    top_layer_mask_by_normal,
)
from metalsurfer.placement.site_enumeration import (
    _cluster_equivalent_sites,
    get_symmetry_aware_sites,
    get_unified_sites,
)
from metalsurfer.placement.site_types import Site, site_kind_from_type_and_supports
from tests.placement._site_systems import BASELINE_AUDIT_SYSTEMS, SiteSystem

BASELINE_PATH = Path(__file__).resolve().parents[1] / "data" / "site_baselines.json"
BASELINE_SCHEMA_VERSION = 1

_OUTWARD_STEP = 0.35
_ALLOWED_SITE_TYPES = frozenset({"atop", "bridge", "hollow", "pore"})


def assert_site_invariants(
    sites: list[Site],
    atoms: Atoms,
    material_type: str,
    *,
    label: str,
    check_motif_geometry: bool = False,
) -> tuple[int, int]:
    """Assert universal geometric, cardinality, and clearance invariants on *sites*.

    Returns ``(outward_ok, outward_total)`` for bare-nuclear outwardness checks
    so callers can enforce material-specific tolerances without duplicating the
    per-site loop.
    """
    assert len(sites) >= 3, f"{label}: empty/too-small catalog"
    n_atoms = len(atoms)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(material_type), dtype=bool)
    symbols = list(atoms.get_chemical_symbols())
    tree = periodic_accessibility_tree(pos, cell, pbc, max_distance=8.0)
    outward_ok = outward_n = 0

    for s in sites:
        st = str(s.site_type)
        assert st in _ALLOWED_SITE_TYPES, label
        assert s.material_type == material_type, label
        xyz = np.asarray(s.xyz, dtype=float)
        normal = np.asarray(s.normal, dtype=float)
        assert np.all(np.isfinite(xyz)) and np.all(np.isfinite(normal)), label
        assert abs(float(np.linalg.norm(normal)) - 1.0) < 1e-5, label
        tb = np.asarray(s.tangent_basis, dtype=float)
        assert tb.shape == (2, 3), label
        assert abs(float(np.linalg.norm(tb[0])) - 1.0) < 1e-5, label
        assert abs(float(np.linalg.norm(tb[1])) - 1.0) < 1e-5, label
        assert abs(float(tb[0] @ tb[1])) < 1e-5, label
        assert abs(float(tb[0] @ normal)) < 1e-5, label
        assert abs(float(tb[1] @ normal)) < 1e-5, label
        assert s.kind == site_kind_from_type_and_supports(st, s.slab_indices), label
        assert all(0 <= int(i) < n_atoms for i in s.slab_indices), label

        nn_here = float(tree.query(xyz.reshape(1, 3), k=1)[0][0])
        assert s.nn_distance is not None
        assert abs(float(s.nn_distance) - nn_here) < 1e-5, label

        if st == "pore" or s.kind == "void":
            assert st == "pore" and not s.slab_indices, (
                f"{label}: void must be pore with empty supports "
                f"(got type={st!r} supports={s.slab_indices})"
            )
            assert s.clearance is not None
            assert float(s.clearance) >= DEFAULT_SITE_VOID_MIN_CLEARANCE - 1e-6, label
            continue

        assert s.slab_indices, f"{label}: wall site missing supports (type={st})"
        assert s.clearance is not None and float(s.clearance) > 0.0, label
        if st == "atop":
            assert len(s.slab_indices) == 1, label
        elif st == "bridge":
            assert len(s.slab_indices) == 2, label
        elif st == "hollow":
            assert len(s.slab_indices) >= 3, label
            assert s.hollow_order == len(s.slab_indices), label

        n_hat = normal / float(np.linalg.norm(normal))
        if check_motif_geometry:
            supp = mic_support_positions(xyz, pos, s.slab_indices, cell=cell, pbc=pbc)
            assert len(supp) == len(s.slab_indices), label
            if st != "bridge":
                assert (
                    abs(float(np.dot(xyz, n_hat)) - float(np.max(supp @ n_hat))) < 1e-5
                ), label
            d_supp = np.linalg.norm(supp - xyz, axis=1)
            if st == "atop":
                assert float(np.min(d_supp)) < 0.35, label
            elif st == "bridge":
                assert float(np.min(d_supp)) > 0.15, label
                if symbols[int(s.slab_indices[0])] == symbols[int(s.slab_indices[1])]:
                    assert abs(float(d_supp[0] - d_supp[1])) <= 0.40 * max(
                        float(np.mean(d_supp)), 1e-6
                    ), label
            elif st == "hollow":
                # Multi-atom hollows must span multiple distant supports; on
                # homonuclear coplanar facets every support is >0.25 Å from the
                # anchor, while heteronuclear oxides (e.g. Ti+O) shift the
                # probe projection closer to the smaller-radius atom.
                assert int(np.sum(d_supp > 0.25)) >= 2, label
                assert float(np.max(d_supp)) > 0.5, label
                same_elem = len({symbols[int(i)] for i in s.slab_indices}) == 1
                if same_elem and float(np.ptp(supp @ n_hat)) < 0.25:
                    assert float(np.min(d_supp)) > 0.25, label

        step = max(_OUTWARD_STEP, 0.35 * float(s.clearance))
        outward_n += 1
        d_fwd = float(tree.query((xyz + step * n_hat).reshape(1, 3), k=1)[0][0])
        d_bwd = float(tree.query((xyz - step * n_hat).reshape(1, 3), k=1)[0][0])
        if d_fwd >= d_bwd - 1e-6:
            outward_ok += 1

    return outward_ok, outward_n


def _exposed_atoms(
    atoms: Atoms, material_type: str, *, slab_tol: float = 0.5
) -> np.ndarray:
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    if material_type == "slab":
        return np.nonzero(top_layer_mask_by_normal(pos, cell, slab_tol))[0]
    if material_type == "nanoparticle":
        if len(pos) < 4:
            return np.arange(len(pos), dtype=int)
        try:
            hull = ConvexHull(pos)
            return np.unique(hull.vertices)
        except QhullError:
            return np.arange(len(pos), dtype=int)
    return np.arange(len(pos), dtype=int)


def measure_system_baseline(
    system: SiteSystem,
) -> tuple[dict[str, Any], list[Site], Atoms, float]:
    """Enumerate default sites and compute deterministic baseline metrics."""
    atoms = system.factory()
    t0 = time.perf_counter()
    raw = get_unified_sites(atoms, material_type=system.material_type, n_jobs=1)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    cell = np.asarray(atoms.get_cell(), dtype=float)
    pbc = np.asarray(material_aware_pbc(system.material_type), dtype=bool)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    syms = list(atoms.get_chemical_symbols())
    radii = framework_radii_from_symbols(syms)

    clustered = _cluster_equivalent_sites(raw, cell)
    sym = get_symmetry_aware_sites(
        atoms, material_type=system.material_type, raw_sites=clustered, n_jobs=1
    )
    sym_n = len(sym)
    sym_by_type = dict(sorted(Counter(str(s.site_type) for s in sym).items()))
    sym_mult_ok = sum(int(s.symmetry_multiplicity or 0) for s in sym) == len(clustered)

    tree = periodic_accessibility_tree(pos, cell, pbc, max_distance=8.0)
    wall = [s for s in clustered if s.kind != "void" and s.site_type != "pore"]
    voids = [s for s in clustered if s.kind == "void" or s.site_type == "pore"]

    hollow_orders: Counter[str] = Counter()
    multi_wall_nn: list[float] = []
    for s in wall:
        if s.site_type == "hollow" and s.hollow_order is not None:
            hollow_orders[str(int(s.hollow_order))] += 1
        if s.site_type in ("bridge", "hollow") and s.nn_distance is not None:
            multi_wall_nn.append(float(s.nn_distance))

    # Vectorized radius-subtracted physical outwardness + bare-nuclear diagnostic.
    clearance_outward_ok = 0
    bare_outward_ok = 0
    outward_total = len(wall)
    if wall:
        wxyz = np.asarray([s.xyz for s in wall], dtype=float)
        wnorm = np.asarray([s.normal for s in wall], dtype=float)
        wnorm = wnorm / np.maximum(np.linalg.norm(wnorm, axis=1, keepdims=True), 1e-12)
        steps = np.asarray(
            [
                max(_OUTWARD_STEP, 0.35 * float(s.clearance or _OUTWARD_STEP))
                for s in wall
            ],
            dtype=float,
        )[:, None]
        fwd_pts = wxyz + steps * wnorm
        bwd_pts = wxyz - steps * wnorm
        c_fwd = batch_clearances(fwd_pts, tree, radii, len(pos))
        c_bwd = batch_clearances(bwd_pts, tree, radii, len(pos))
        clearance_outward_ok = int(np.count_nonzero(c_fwd >= c_bwd - 1e-6))

        d_fwd = np.asarray(tree.query(fwd_pts, k=1)[0], dtype=float).ravel()
        d_bwd = np.asarray(tree.query(bwd_pts, k=1)[0], dtype=float).ravel()
        bare_outward_ok = int(np.count_nonzero(d_fwd >= d_bwd - 1e-6))

    void_clears: list[float] = []
    if voids:
        vxyz = np.asarray([s.xyz for s in voids], dtype=float)
        vc = batch_clearances(vxyz, tree, radii, len(pos))
        void_clears = [float(x) for x in vc]

    exposed = _exposed_atoms(atoms, system.material_type)
    covered = 0
    if wall and len(exposed) > 0:
        wxyz_cov = np.asarray([s.xyz for s in wall], dtype=float)
        wtree = periodic_accessibility_tree(wxyz_cov, cell, pbc, max_distance=6.0)
        dmin = np.asarray(wtree.query(pos[exposed], k=1)[0], dtype=float).ravel()
        cutoffs = np.maximum(2.0 * radii[exposed], 2.5)
        covered = int(np.sum(dmin <= cutoffs))

    record: dict[str, Any] = {
        "material_type": system.material_type,
        "order": system.order,
        "n_atoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "clustered_total": len(clustered),
        "clustered_by_type": dict(
            sorted(Counter(str(s.site_type) for s in clustered).items())
        ),
        "hollow_orders": dict(sorted(hollow_orders.items(), key=lambda kv: int(kv[0]))),
        "sym_total": sym_n,
        "sym_by_type": sym_by_type,
        "sym_mult_ok": sym_mult_ok,
        "clearance_outward_ok": clearance_outward_ok,
        "clearance_outward_total": outward_total,
        "bare_outward_ok": bare_outward_ok,
        "exposed_covered": covered,
        "exposed_total": int(len(exposed)),
        "wall_nn_median": (
            round(float(np.median(multi_wall_nn)), 3) if multi_wall_nn else None
        ),
        "void_clear_min": round(min(void_clears), 3) if void_clears else None,
        "void_clear_max": round(max(void_clears), 3) if void_clears else None,
    }
    return record, clustered, atoms, round(dt_ms, 1)


def load_committed_baselines(path: Path = BASELINE_PATH) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported site baseline schema_version={payload.get('schema_version')!r}"
        )
    return dict(payload["systems"])


def write_committed_baselines(
    records: dict[str, dict[str, Any]], path: Path = BASELINE_PATH
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "systems": dict(sorted(records.items())),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def diff_baseline_record(
    expected: dict[str, Any], actual: dict[str, Any], *, float_atol: float = 1e-3
) -> list[str]:
    """Return human-readable mismatch descriptions between expected and actual."""
    diffs: list[str] = []
    float_keys = {
        "wall_nn_median",
        "void_clear_min",
        "void_clear_max",
    }
    all_keys = sorted(set(expected) | set(actual))
    for k in all_keys:
        if k not in expected:
            diffs.append(f"unexpected key {k}={actual[k]!r}")
            continue
        if k not in actual:
            diffs.append(f"missing key {k} (expected {expected[k]!r})")
            continue
        ev, av = expected[k], actual[k]
        if k in float_keys:
            if (ev is None) != (av is None):
                diffs.append(f"{k}: expected {ev!r}, got {av!r}")
            elif ev is not None and not np.isclose(
                float(ev), float(av), atol=float_atol, rtol=0.0
            ):
                diffs.append(f"{k}: expected {ev:.3f}, got {av:.3f}")
        elif ev != av:
            diffs.append(f"{k}: expected {ev!r}, got {av!r}")
    return diffs


def _format_row(
    name: str,
    r: dict[str, Any],
    dt_ms: float | None = None,
) -> str:
    bt = " ".join(f"{k[0]}:{v}" for k, v in r["clustered_by_type"].items())
    ho = ",".join(f"{k}x{v}" for k, v in r["hollow_orders"].items()) or "-"
    sym_s = str(r["sym_total"]) if r["sym_total"] is not None else "-"
    tot = int(r["clearance_outward_total"])
    c_out = f"{100.0 * r['clearance_outward_ok'] / tot:.0f}%" if tot else "-"
    b_out = f"{100.0 * r['bare_outward_ok'] / tot:.0f}%" if tot else "-"
    exp_s = f"{r['exposed_covered']}/{r['exposed_total']}"
    vc_s = (
        f"{r['void_clear_min']:.2f}..{r['void_clear_max']:.2f}"
        if r["void_clear_min"] is not None
        else "-"
    )
    wc_s = f"{r['wall_nn_median']:.3f}" if r["wall_nn_median"] is not None else "-"
    ms_s = f"{dt_ms:6.1f}" if dt_ms is not None else "     -"
    return (
        f"{name:34s} {r['material_type'][:4]:4s} {r['n_atoms']:4d} {ms_s} "
        f"{r['clustered_total']:5d} {bt:28s} {ho:12s} {sym_s:>4s} "
        f"{c_out:>5s} {b_out:>5s} {exp_s:>7s} {wc_s:>10s} {vc_s:>11s}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit 37 site-enumeration baselines.")
    parser.add_argument(
        "--update",
        action="store_true",
        help="Write measured baselines to tests/data/site_baselines.json.",
    )
    parser.add_argument(
        "--quick-only",
        action="store_true",
        help="Run only non-slow systems (33 fast systems).",
    )
    args = parser.parse_args(argv)

    systems = [s for s in BASELINE_AUDIT_SYSTEMS if not (args.quick_only and s.slow)]
    committed: dict[str, dict[str, Any]] | None = None
    if BASELINE_PATH.exists():
        committed = load_committed_baselines(BASELINE_PATH)

    header = (
        f"{'System':34s} {'Mat':4s} {'Nat':>4s} {'ms':>6s} {'Clust':>5s} "
        f"{'ByType':28s} {'HOrd':12s} {'Sym':>4s} "
        f"{'COut%':>5s} {'BOut%':>5s} {'ExpCov':>7s} {'WallC':>10s} {'VoidC':>11s}"
    )
    print(header)
    print("-" * len(header))

    results: dict[str, dict[str, Any]] = {}
    any_diff = False
    for system in systems:
        rec, _sites, _atoms, dt_ms = measure_system_baseline(system)
        results[system.name] = rec
        print(_format_row(system.name, rec, dt_ms))
        if committed is not None and system.name in committed:
            diffs = diff_baseline_record(committed[system.name], rec)
            if diffs:
                any_diff = True
                print(f"  DIFF: {'; '.join(diffs)}")

    if args.update:
        if args.quick_only:
            print("Refusing --update with --quick-only (would drop slow systems).")
            return 2
        write_committed_baselines(results, BASELINE_PATH)
        print(f"\nUpdated {BASELINE_PATH} ({len(results)} systems).")
        return 0

    return 1 if any_diff else 0


if __name__ == "__main__":
    sys.exit(main())
