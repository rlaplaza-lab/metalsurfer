"""Shared cache-key serialization helpers for placement modules."""

from __future__ import annotations

import struct
import threading
from collections.abc import Hashable

import numpy as np
from ase import Atoms

from ..config import AdsorptionConfig


def _pack_optional_float(value: float | None) -> bytes:
    """Serialize an optional float to a stable, comparable byte string.

    ``None`` and ``NaN`` both pack to a distinguishable sentinel so that cache
    keys treat "unset" consistently regardless of how the caller represents it.
    """
    if value is None or np.isnan(value):
        return b"\x00" + struct.pack("<d", float("nan"))
    return b"\x01" + struct.pack("<d", float(value) + 0.0)


def pack_voronoi_site_config_bytes(
    config: AdsorptionConfig,
    material_type: str,
    *,
    equivalence_tolerance_leading: bool = False,
    append_min_adsorbate_separation: bool = False,
) -> bytes:
    """Pack Voronoi/site-enumeration knobs shared across placement cache keys."""
    equiv = struct.pack("<d", float(config.site_equivalence_tolerance) + 0.0)
    head = (
        _pack_optional_float(config.voronoi_probe_radius)
        + _pack_optional_float(config.voronoi_max_site_distance)
        + _pack_optional_float(config.top_layer_tolerance)
        + struct.pack("<d", float(config.planar_z_variance_threshold) + 0.0)
    )
    generator = str(config.site_generator)
    tail = (
        struct.pack("<?", bool(config.voronoi_site_enrichment))
        + struct.pack("<?", bool(config.voronoi_auto_widen))
        + b"\x00"
        + str(config.site_classification_method).encode("utf-8")
        + b"\x00"
        + generator.encode("utf-8")
        + b"\x00"
        + str(material_type).encode("utf-8")
        + b"\x00"
    )
    if generator == "adaptive_grid":
        tail += (
            b"ags\x00"
            + str(config.side_policy).encode("utf-8")
            + b"\x00"
            + _pack_optional_float(config.adaptive_grid_spacing)
            + struct.pack("<i", int(config.adaptive_grid_refine_levels))
            + _pack_optional_float(config.adaptive_grid_nms_framework_scale)
        )
    elif generator == "rolling_probe":
        tail += b"rps\x00" + str(config.side_policy).encode("utf-8") + b"\x00"
    cfg_bytes = (
        equiv + head + tail if equivalence_tolerance_leading else head + equiv + tail
    )
    if append_min_adsorbate_separation:
        cfg_bytes += struct.pack("<d", float(config.min_adsorbate_separation) + 0.0)
    return cfg_bytes


def pack_atoms_geometry_bytes(atoms: Atoms, *, include_pbc: bool = False) -> bytes:
    """Pack positions, cell, atomic numbers; optionally PBC (byte-stable order)."""
    pos = np.ascontiguousarray(
        np.asarray(atoms.get_positions(), dtype=np.float64) + 0.0,
        dtype="<f8",
    )
    cell = np.ascontiguousarray(
        np.asarray(atoms.get_cell(), dtype=np.float64) + 0.0,
        dtype="<f8",
    )
    numbers = np.ascontiguousarray(
        np.asarray(atoms.get_atomic_numbers()),
        dtype="<i4",
    )
    parts = [
        struct.pack("<i", int(len(atoms))),
        pos.tobytes(),
        cell.tobytes(),
    ]
    if include_pbc:
        pbc = np.ascontiguousarray(
            np.asarray(atoms.get_pbc(), dtype=bool),
            dtype=np.uint8,
        )
        parts.append(pbc.tobytes())
    parts.append(numbers.tobytes())
    return b"".join(parts)


class BoundedFifoCache[T]:
    """Thread-safe insertion-ordered cache; drops the oldest entry on overflow."""

    def __init__(self, max_entries: int) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries = int(max_entries)
        self._store: dict[Hashable, T] = {}
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> T | None:
        with self._lock:
            return self._store.get(key)

    def store(self, key: Hashable, value: T) -> T:
        with self._lock:
            if key in self._store:
                return self._store[key]
            if len(self._store) >= self._max_entries:
                self._store.pop(next(iter(self._store)))
            self._store[key] = value
            return value

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
