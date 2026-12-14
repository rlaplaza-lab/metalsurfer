"""Aromatic heuristics, parallel fraction, and adsorbate orientation."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .._rdkit import require_rdkit_chem
from ..models import PlacementSpec
from . import geometry as geom
from ._constants import (
    _PARALLEL_FRACTION_HIGH_BINDER_RATIO,
    _PARALLEL_FRACTION_HIGH_RATIO_CUTOFF,
    _PARALLEL_FRACTION_LOW_BINDER_RATIO,
    _PARALLEL_FRACTION_MEDIUM_BINDER_RATIO,
    _PARALLEL_FRACTION_MEDIUM_RATIO_CUTOFF,
    _PARALLEL_FRACTION_NO_BINDERS,
    _PARALLEL_FRACTION_NO_RING,
    _PARALLEL_FRACTION_SINGLE_BINDER,
)


def _is_flat_aromatic(
    shape: str,
    smiles: str | None,
    symbols: list[str],
) -> bool:
    """Check whether the adsorbate is flat with aromatic EN atoms (parallel-placement candidate).

    With SMILES, requires RDKit aromatic rings plus binders (electronegative
    elements, formal charges, or exclusive ``[atom:map]`` tags). Without
    SMILES, any flat molecule that has binder candidates qualifies
    (no aromatic-ring check is possible from symbols alone).
    """
    if smiles is not None:
        return shape != "linear" and _is_flat_aromatic_with_en(smiles)
    if shape != "flat":
        return False
    binders = geom._binding_atom_candidates(symbols)
    return bool(binders)


@lru_cache(maxsize=512)
def _parse_smiles_metadata(
    smiles: str,
) -> tuple[tuple[str, ...], int, tuple[int, ...], tuple[int, ...]] | None:
    """Parse *smiles* in one pass, preserving explicit atom-mapped ``[H:1]`` hydrogens.

    Returns ``(symbols, n_aromatic, tagged_indices, charged_indices)``, or
    ``None`` when RDKit rejects *smiles*.
    """
    Chem = require_rdkit_chem("placement aromatic and ring heuristics")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        return None
    if mol.GetNumAtoms() > 1:
        rm_params = Chem.RemoveHsParameters()
        rm_params.removeMapped = False
        mol = Chem.RemoveHs(mol, rm_params)
    symbols = tuple(a.GetSymbol() for a in mol.GetAtoms())
    n_aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    tagged: list[int] = []
    charged: list[int] = []
    for a in mol.GetAtoms():
        idx = int(a.GetIdx())
        if a.GetAtomMapNum() != 0:
            tagged.append(idx)
        if a.GetFormalCharge() != 0:
            charged.append(idx)
    return symbols, n_aromatic, tuple(tagged), tuple(charged)


def _smiles_aromatic_binder_info(smiles: str) -> tuple[bool, int] | None:
    """Return ``(flat_aromatic_with_en, n_aromatic_atoms)`` from cached SMILES metadata."""
    meta = _parse_smiles_metadata(smiles)
    if meta is None:
        return None
    symbols, n_aromatic, tagged, charged = meta
    if tagged:
        binders = geom._binding_atom_candidates(list(symbols), tagged, exclusive=True)
    else:
        binders = geom._binding_atom_candidates(list(symbols), charged)
    return bool(n_aromatic > 0 and binders), n_aromatic


def _smiles_tag_charge_indices(
    smiles: str,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Return ``(tagged_indices, charged_indices)`` for *smiles* (preserving ``[H:1]``).

    *tagged* atoms have a nonzero RDKit atom-map number (``[C:1]``, ``[H:1]``);
    *charged* atoms have a nonzero formal charge (``[CH2+]``, ``[C-]``).
    An atom can appear in both. ``None`` marks a failed parse.
    """
    meta = _parse_smiles_metadata(smiles)
    if meta is None:
        return None
    _symbols, _n_aromatic, tagged, charged = meta
    return tagged, charged


def _adsorbate_binder_indices(
    symbols: list[str],
    smiles: str | None,
) -> list[int]:
    """Return the resolved EN-down binder pool for *symbols* / *smiles*.

    When the SMILES has one or more ``[atom:map]`` tags (``:1``, ``:2``, …),
    those tagged atoms are the *exclusive* binder set — element-based EN
    atoms and untagged formal charges are ignored so sampling focuses on
    experimentally known contact points. Without tags, binders are the
    electronegative elements (O, N, S, halogens) union formally charged
    atoms. Without SMILES, only element-based binders are used.
    """
    if smiles is None:
        return geom._binding_atom_candidates(symbols)
    info = _smiles_tag_charge_indices(smiles)
    if info is None:
        return geom._binding_atom_candidates(symbols)
    tagged, charged = info
    if tagged:
        return geom._binding_atom_candidates(symbols, tagged, exclusive=True)
    return geom._binding_atom_candidates(symbols, charged)


def _marked_binder_indices(smiles: str | None) -> tuple[int, ...]:
    """SMILES indices passed into geometry for EN-down (tags or charges).

    When tags are present they are returned alone (exclusive mode); otherwise
    charged-atom indices. Empty when there is no SMILES or parse fails.
    Prefer :func:`_adsorbate_binder_indices` for the full resolved binder list.
    """
    if smiles is None:
        return ()
    info = _smiles_tag_charge_indices(smiles)
    if info is None:
        return ()
    tagged, charged = info
    return tagged if tagged else charged


def _exclusive_marked_binders(smiles: str | None) -> bool:
    """Return whether EN-down should use tagged atoms exclusively."""
    if smiles is None:
        return False
    info = _smiles_tag_charge_indices(smiles)
    return bool(info is not None and info[0])


def _is_flat_aromatic_with_en(smiles: str) -> bool:
    """Check whether the molecule has aromatic rings and electronegative (binding) atoms.

    Uses the heavy-atom SMILES graph only (no explicit H addition); aromaticity
    and binder identity are defined on heavy atoms.
    """
    info = _smiles_aromatic_binder_info(smiles)
    return bool(info is not None and info[0])


def _aromatic_ring_atom_count(smiles: str) -> int | None:
    """Return aromatic heavy-atom count for *smiles*, or None if parse fails."""
    info = _smiles_aromatic_binder_info(smiles)
    return None if info is None else info[1]


def _estimate_parallel_fraction(
    symbols: list[str],
    smiles: str | None,
) -> float:
    """Estimate the fraction of placements that should be parallel (π-stacking).

    Returns a value in [0.3, 0.8] based on binder count and (when SMILES is
    available) aromatic ring size:

    - no binders (e.g. benzene) → 0.8
    - single binder (e.g. pyridine, phenol) → 0.3
    - multiple binders: ratio of binders to ring atoms selects 0.8 / 0.5 / 0.3

    Without SMILES, ring size falls back to the carbon-atom count, so the same
    molecule can score differently than with SMILES binders (formal charges
    and exclusive ``[atom:map]`` tags).
    """
    binders = _adsorbate_binder_indices(symbols, smiles)
    n_binders = len(binders)
    if n_binders == 0:
        return _PARALLEL_FRACTION_NO_BINDERS
    if n_binders == 1:
        return _PARALLEL_FRACTION_SINGLE_BINDER

    n_ring = 0
    if smiles is not None:
        counted = _aromatic_ring_atom_count(smiles)
        if counted is not None:
            n_ring = counted
    if n_ring == 0:
        n_ring = sum(1 for s in symbols if s == "C")

    if n_ring == 0:
        return _PARALLEL_FRACTION_NO_RING
    ratio = n_binders / n_ring
    if ratio >= _PARALLEL_FRACTION_HIGH_RATIO_CUTOFF:
        return _PARALLEL_FRACTION_HIGH_BINDER_RATIO
    if ratio >= _PARALLEL_FRACTION_MEDIUM_RATIO_CUTOFF:
        return _PARALLEL_FRACTION_MEDIUM_BINDER_RATIO
    return _PARALLEL_FRACTION_LOW_BINDER_RATIO


@dataclass
class OrientedAdsorbate:
    """Canonical-frame adsorbate after orientation, before site translation."""

    rotated_pos: np.ndarray
    quat: np.ndarray  # (w, x, y, z)


def _finish_orientation(
    base_pos: np.ndarray,
    normal: np.ndarray,
    spec: PlacementSpec,
    *,
    R_base: np.ndarray,
    tangent_basis: np.ndarray | None = None,
) -> OrientedAdsorbate:
    rotated_pos, R_tilt = geom._rotation_with_tilt(
        base_pos,
        normal,
        spec.tilt_deg,
        spec.azimuth_deg,
        tangent_basis=tangent_basis,
    )
    R_total = R_tilt @ R_base
    quat = geom.rotation_matrix_to_quaternion(R_total)
    return OrientedAdsorbate(
        rotated_pos=rotated_pos,
        quat=np.asarray(quat, dtype=float),
    )


def _orient_parallel(
    canonical_pos: np.ndarray,
    *,
    normal: np.ndarray,
    spec: PlacementSpec,
    tangent_basis: np.ndarray | None = None,
) -> OrientedAdsorbate:
    base_pos, R_base = geom._flat_orientation_from_principal_axis(
        canonical_pos,
        normal,
        azimuth_in_plane_deg=spec.azimuth_in_plane_deg,
        face_flip=spec.face_flip,
    )
    return _finish_orientation(
        base_pos, normal, spec, R_base=R_base, tangent_basis=tangent_basis
    )


def _orient_binder_aligned(
    canonical_pos: np.ndarray,
    *,
    normal: np.ndarray,
    symbols: list[str],
    spec: PlacementSpec,
    marked_indices: Sequence[int] = (),
    exclusive_marked: bool = False,
    tangent_basis: np.ndarray | None = None,
) -> OrientedAdsorbate:
    base_pos, R_base = geom._surface_aligned_rotation(
        canonical_pos,
        normal,
        symbols,
        en_binder_index=spec.en_atom_index,
        marked_indices=marked_indices,
        exclusive_marked=exclusive_marked,
    )
    return _finish_orientation(
        base_pos, normal, spec, R_base=R_base, tangent_basis=tangent_basis
    )


def _orient_vertical(
    canonical_pos: np.ndarray,
    *,
    normal: np.ndarray,
    symbols: list[str],
    spec: PlacementSpec,
    marked_indices: Sequence[int] = (),
    exclusive_marked: bool = False,
    tangent_basis: np.ndarray | None = None,
) -> OrientedAdsorbate:
    base_pos, R_base = geom._vertical_orientation_from_principal_axis(
        canonical_pos,
        normal,
        symbols,
        en_binder_index=spec.en_atom_index,
        marked_indices=marked_indices,
        exclusive_marked=exclusive_marked,
        face_flip=spec.face_flip,
    )
    return _finish_orientation(
        base_pos, normal, spec, R_base=R_base, tangent_basis=tangent_basis
    )


def orient_from_spec(
    canonical_pos: np.ndarray,
    *,
    normal: np.ndarray,
    symbols: list[str],
    spec: PlacementSpec,
    marked_indices: Sequence[int] = (),
    exclusive_marked: bool = False,
    tangent_basis: np.ndarray | None = None,
) -> OrientedAdsorbate:
    """Select parallel, vertical, or binder-aligned orientation from *spec.orientation_type*.

    Parameters
    ----------
    canonical_pos
        Canonical adsorbate positions.
    normal
        Surface normal vector.
    symbols
        Chemical symbols of the adsorbate atoms.
    spec
        :class:`~metalsurfer.models.PlacementSpec` defining the orientation.
    marked_indices
        Conformer indices of tagged (or, without tags, charged) atoms from
        the SMILES graph.
    exclusive_marked
        When True, only *marked_indices* are EN-down binders (``[atom:map]``
        tags present). When False, they merge with electronegative elements.
    tangent_basis
        Optional site ``(2, 3)`` tangent frame for azimuth zero.
    """
    marked = tuple(marked_indices) if marked_indices is not None else ()
    if spec.orientation_type == "parallel":
        return _orient_parallel(
            canonical_pos,
            normal=normal,
            spec=spec,
            tangent_basis=tangent_basis,
        )
    if spec.orientation_type == "vertical":
        return _orient_vertical(
            canonical_pos,
            normal=normal,
            symbols=symbols,
            spec=spec,
            marked_indices=marked,
            exclusive_marked=exclusive_marked,
            tangent_basis=tangent_basis,
        )
    return _orient_binder_aligned(
        canonical_pos,
        normal=normal,
        symbols=symbols,
        spec=spec,
        marked_indices=marked,
        exclusive_marked=exclusive_marked,
        tangent_basis=tangent_basis,
    )
