"""Aromatic heuristics, parallel fraction, and adsorbate orientation."""

import logging
from collections import Counter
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

logger = logging.getLogger(__name__)


def _smiles_matches_heavy_composition(
    symbols: Sequence[str],
    smiles: str,
    smiles_symbols: tuple[str, ...],
) -> bool:
    """Return True when non-H element counts agree; warn on mismatch."""
    sym_heavy = Counter(s for s in symbols if s != "H")
    smi_heavy = Counter(s for s in smiles_symbols if s != "H")
    if sym_heavy == smi_heavy:
        return True
    logger.warning(
        "SMILES %r heavy-atom composition %s does not match conformer symbols %s; "
        "falling back to SMILES-less orientation heuristic",
        smiles,
        dict(smi_heavy),
        dict(sym_heavy),
    )
    return False


def _is_flat_aromatic(
    shape: str,
    smiles: str | None,
    symbols: list[str],
) -> bool:
    """Check whether the adsorbate is a non-linear aromatic with EN/marked binders.

    With SMILES, requires RDKit aromatic rings plus binders resolved against
    conformer *symbols* (electronegative elements, formal charges, or exclusive
    ``[atom:map]`` tags) so substituted aromatics (phenol, hydroxybenzyl,
    tagged ethylbenzene) still mix parallel π-stacking with binder-down poses.
    Without SMILES (or on heavy-atom composition mismatch), any flat molecule
    with binder candidates qualifies.
    """
    if smiles is not None:
        meta = _parse_smiles_metadata(smiles)
        if meta is None:
            return False
        if _smiles_matches_heavy_composition(symbols, smiles, meta[0]):
            return (
                shape not in ("atomic", "linear")
                and meta[1] > 0
                and bool(_adsorbate_binder_indices(symbols, smiles))
            )
    return shape == "flat" and bool(geom._binding_atom_candidates(symbols))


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
    symbols: list[str] = []
    n_aromatic = 0
    tagged: list[int] = []
    charged: list[int] = []
    for a in mol.GetAtoms():
        symbols.append(a.GetSymbol())
        if a.GetIsAromatic():
            n_aromatic += 1
        idx = int(a.GetIdx())
        if a.GetAtomMapNum() != 0:
            tagged.append(idx)
        if a.GetFormalCharge() != 0:
            charged.append(idx)
    return tuple(symbols), n_aromatic, tuple(tagged), tuple(charged)


def _marked_binders(
    smiles: str | None,
    symbols: Sequence[str] | None = None,
) -> tuple[tuple[int, ...], bool]:
    """Return ``(marked_indices, exclusive_marked)`` in a single cached lookup.

    When *symbols* is provided, validates that every marked index is in bounds
    and agrees with the SMILES element; mismatches warn and fall back to
    ``((), False)`` so electronegative-element binders still apply.
    """
    if smiles is None:
        return (), False
    meta = _parse_smiles_metadata(smiles)
    if meta is None:
        return (), False
    smiles_symbols, _n_aromatic, tagged, charged = meta
    marked, exclusive = (tagged, True) if tagged else (charged, False)
    if not marked or symbols is None:
        return marked, exclusive
    n_sym = len(symbols)
    if n_sym < len(smiles_symbols) or any(
        i >= n_sym or symbols[i] != smiles_symbols[i] for i in marked
    ):
        logger.warning(
            "SMILES binder indices %s do not match conformer symbols "
            "(conformer len=%d vs SMILES len=%d); ignoring SMILES binder tags for %r",
            marked,
            n_sym,
            len(smiles_symbols),
            smiles,
        )
        return (), False
    return marked, exclusive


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
    marked, exclusive = _marked_binders(smiles, symbols)
    return geom._binding_atom_candidates(symbols, marked, exclusive=exclusive)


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
    meta = None
    if smiles is not None and (parsed := _parse_smiles_metadata(smiles)) is not None:
        if _smiles_matches_heavy_composition(symbols, smiles, parsed[0]):
            meta = parsed
        else:
            smiles = None
    n_binders = len(_adsorbate_binder_indices(symbols, smiles))
    if n_binders == 0:
        return _PARALLEL_FRACTION_NO_BINDERS
    if n_binders == 1:
        return _PARALLEL_FRACTION_SINGLE_BINDER

    n_ring = meta[1] if meta is not None else 0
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
    marked = tuple(marked_indices)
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
    elif spec.orientation_type in ("EN-down", "round"):
        base_pos, R_base = geom._surface_aligned_rotation(
            canonical_pos,
            normal,
            symbols,
            en_binder_index=spec.en_atom_index,
            marked_indices=marked,
            exclusive_marked=exclusive_marked,
        )
    else:
        raise ValueError(
            f"Unknown orientation_type {spec.orientation_type!r}; "
            "expected one of 'parallel', 'vertical', 'EN-down', 'round'"
        )
    return _finish_orientation(
        base_pos, normal, spec, R_base=R_base, tangent_basis=tangent_basis
    )
