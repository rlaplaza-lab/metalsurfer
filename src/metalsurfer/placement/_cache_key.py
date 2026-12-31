"""Shared cache-key serialization helpers for placement modules."""

from __future__ import annotations

import hashlib
import struct
import threading
from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from ase import Atoms

from .._numeric_defaults import DEFAULT_SITE_VOID_MIN_CLEARANCE
from ..config import AdsorptionConfig

if TYPE_CHECKING:
    from .site_types import Site


def pack_site_config_bytes(
    config: AdsorptionConfig,
    material_type: str,
    *,
    append_min_adsorbate_separation: bool = False,
    include_top_layer_tolerance: bool = False,
) -> bytes:
    """Pack site-enumeration knobs shared across placement cache keys."""
    void_min = (
        DEFAULT_SITE_VOID_MIN_CLEARANCE
        if config.site_void_min_clearance is None
        else float(config.site_void_min_clearance)
    )
    top_layer_tol = (
        float(config.top_layer_tolerance)
        if (config.site_generator == "topology" or include_top_layer_tolerance)
        else 0.0
    )
    head = struct.pack(
        "<dddddd?",
        float(config.site_probe_radius) + 0.0,
        float(config.site_contact_tolerance) + 0.0,
        void_min + 0.0,
        float(config.binding_distance_threshold) + 0.0,
        top_layer_tol + 0.0,
        float(config.site_equivalence_tolerance) + 0.0,
        bool(config.site_include_voids),
    )
    tail = (
        str(config.site_generator).encode("utf-8")
        + b"\x00"
        + str(material_type).encode("utf-8")
        + b"\x00"
        + str(config.side_policy).encode("utf-8")
        + b"\x00"
    )
    cfg_bytes = head + tail
    if append_min_adsorbate_separation:
        cfg_bytes += struct.pack("<d", float(config.min_adsorbate_separation) + 0.0)
    return cfg_bytes


def _pack_f64_bytes(arr: object, *, decimals: int | None = None) -> bytes:
    """Canonical little-endian float64 bytes with ``-0.0`` normalized to ``+0.0``."""
    data = np.asarray(arr, dtype=np.float64)
    if decimals is not None:
        data = np.round(data, int(decimals))
    return np.ascontiguousarray(data + 0.0, dtype="<f8").tobytes()


def pack_atoms_geometry_bytes(atoms: Atoms, *, include_pbc: bool = False) -> bytes:
    """Pack positions, cell, atomic numbers; optionally PBC (byte-stable order)."""
    numbers = np.ascontiguousarray(
        np.asarray(atoms.get_atomic_numbers()),
        dtype="<i4",
    )
    parts = [
        struct.pack("<i", len(atoms)),
        _pack_f64_bytes(atoms.get_positions()),
        _pack_f64_bytes(atoms.get_cell()),
    ]
    if include_pbc:
        pbc = np.ascontiguousarray(
            np.asarray(atoms.get_pbc(), dtype=bool),
            dtype=np.uint8,
        )
        parts.append(pbc.tobytes())
    parts.append(numbers.tobytes())
    return b"".join(parts)


def digest_site_list(
    sites: Sequence[Site] | None,
    *,
    full_metadata: bool = True,
    decimals: int | None = None,
) -> bytes:
    """Return a SHA-256 digest of *sites* with length-prefixed framing.

    When *full_metadata* is True, hashes every site geometry and metadata
    field. When False, hashes ``xyz``, ``normal``, ``site_type``, and
    length-prefixed ``slab_indices`` (optionally rounded to *decimals*).
    """
    hasher = hashlib.sha256()
    if sites is None:
        hasher.update(b"\x00")
        return hasher.digest()
    hasher.update(b"\x01" + struct.pack("<i", len(sites)))
    for s in sites:
        for vec in (s.xyz, s.normal):
            hasher.update(_pack_f64_bytes(vec, decimals=decimals))
        hasher.update(
            struct.pack(
                f"<i{len(s.slab_indices)}i",
                len(s.slab_indices),
                *s.slab_indices,
            )
        )
        if not full_metadata:
            hasher.update(str(s.site_type).encode("utf-8") + b"\x00")
            continue
        if s.tangent_basis is not None:
            hasher.update(b"\x01" + _pack_f64_bytes(s.tangent_basis, decimals=decimals))
        else:
            hasher.update(b"\x00")
        hasher.update(
            f"{s.site_type}\x00{s.material_type}\x00"
            f"{s.site_source}\x00{s.kind}\x00".encode()
        )
        hasher.update(repr(s.env_fingerprint).encode("utf-8") + b"\x00")
        hasher.update(
            struct.pack(
                "<i?d?di",
                -1 if s.hollow_order is None else int(s.hollow_order),
                s.clearance is not None,
                0.0 if s.clearance is None else float(s.clearance) + 0.0,
                s.nn_distance is not None,
                0.0 if s.nn_distance is None else float(s.nn_distance) + 0.0,
                -1 if s.symmetry_multiplicity is None else int(s.symmetry_multiplicity),
            )
        )
    return hasher.digest()


class BoundedFifoCache[T]:
    """Thread-safe insertion-ordered cache; drops the oldest entry on overflow."""

    def __init__(self, max_entries: int) -> None:
        """Initialize the cache with a positive *max_entries* capacity."""
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries = int(max_entries)
        self._store: dict[Hashable, T] = {}
        self._lock = threading.Lock()

    @overload
    def get(self, key: Hashable) -> T | None: ...

    @overload
    def get[D](self, key: Hashable, default: D) -> T | D: ...

    def get(self, key: Hashable, default: Any = None) -> Any:
        """Return the cached value for *key*, or *default* if absent."""
        with self._lock:
            return self._store.get(key, default)

    def store(self, key: Hashable, value: T) -> T:
        """Insert *value* under *key* (evicting oldest on overflow) and return the stored value."""
        with self._lock:
            if key in self._store:
                return self._store[key]
            if len(self._store) >= self._max_entries:
                self._store.pop(next(iter(self._store)))
            self._store[key] = value
            return value

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        """Return the current number of cached entries."""
        with self._lock:
            return len(self._store)
