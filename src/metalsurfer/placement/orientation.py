"""Aromatic heuristics, parallel fraction, and adsorbate orientation."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .._rdkit import parse_smiles_preserving_mapped_hs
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
    """Check whether the adsorbate is a non-linear aromatic with EN/marked binders.

    With SMILES, requires RDKit aromatic rings plus binders (electronegative
    elements, formal charges, or exclusive ``[atom:map]`` tags) so substituted
    aromatics (phenol, hydroxybenzyl, tagged ethylbenzene) still mix parallel
    π-stacking with binder-down poses. Without SMILES, any flat molecule with
    binder candidates qualifies.
    """
    if smiles is not None:
        return shape not in ("atomic", "linear") and _is_flat_aromatic_with_en(smiles)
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
    mol = parse_smiles_preserving_mapped_hs(
        smiles, feature="placement aromatic and ring heuristics"
    )
    if mol is None:
        return None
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


def _smiles_tag_charge_indices(
    smiles: str,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Return ``(tagged_indices, charged_indices)`` for *smiles*, or ``None`` if invalid."""
    meta = _parse_smiles_metadata(smiles)
    return None if meta is None else (meta[2], meta[3])


def _marked_binders(smiles: str | None) -> tuple[tuple[int, ...], bool]:
    """Return ``(marked_indices, exclusive_marked)`` in a single cached lookup."""
    if smiles is None:
        return (), False
    meta = _parse_smiles_metadata(smiles)
    if meta is None:
        return (), False
    _symbols, _n_aromatic, tagged, charged = meta
    if tagged:
        return tagged, True
    return charged, False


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
    marked, exclusive = _marked_binders(smiles)
    return geom._binding_atom_candidates(symbols, marked, exclusive=exclusive)


def _marked_binder_indices(smiles: str | None) -> tuple[int, ...]:
    """SMILES indices passed into geometry for EN-down (tags or charges)."""
    return _marked_binders(smiles)[0]


def _exclusive_marked_binders(smiles: str | None) -> bool:
    """Return whether EN-down should use tagged atoms exclusively."""
    return _marked_binders(smiles)[1]


def _is_flat_aromatic_with_en(smiles: str) -> bool:
    """Check whether the molecule has aromatic rings and electronegative (binding) atoms.

    Uses the heavy-atom SMILES graph only (no explicit H addition); aromaticity
    and binder identity are defined on heavy atoms.
    """
    meta = _parse_smiles_metadata(smiles)
    if meta is None:
        return False
    symbols, n_aromatic, tagged, charged = meta
    if n_aromatic <= 0:
        return False
    binders = (
        geom._binding_atom_candidates(list(symbols), tagged, exclusive=True)
        if tagged
        else geom._binding_atom_candidates(list(symbols), charged)
    )
    return bool(binders)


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
        meta = _parse_smiles_metadata(smiles)
        if meta is not None:
            n_ring = meta[1]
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
        base_pos, R_base = geom._flat_orientation_from_principal_axis(
            canonical_pos,
            normal,
            azimuth_in_plane_deg=spec.azimuth_in_plane_deg,
            face_flip=spec.face_flip,
        )
    elif spec.orientation_type == "vertical":
        base_pos, R_base = geom._vertical_orientation_from_principal_axis(
            canonical_pos,
            normal,
            symbols,
            en_binder_index=spec.en_atom_index,
            marked_indices=marked,
            exclusive_marked=exclusive_marked,
            face_flip=spec.face_flip,
        )
    else:
        base_pos, R_base = geom._surface_aligned_rotation(
            canonical_pos,
            normal,
            symbols,
            en_binder_index=spec.en_atom_index,
            marked_indices=marked,
            exclusive_marked=exclusive_marked,
        )
    return _finish_orientation(
        base_pos, normal, spec, R_base=R_base, tangent_basis=tangent_basis
    )
