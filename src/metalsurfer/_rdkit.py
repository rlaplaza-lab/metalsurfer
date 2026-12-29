"""Shared optional RDKit ``Chem`` / ``AllChem`` accessors."""

import logging
from typing import Any

from .exceptions import DependencyMissingError

logger = logging.getLogger(__name__)
_RDKIT_INSTALL_HINT = "Install it with: pip install rdkit"

Chem: Any = None
try:
    from rdkit import Chem as _Chem

    Chem = _Chem
except ImportError:
    logger.debug("RDKit Chem optional import unavailable", exc_info=True)

AllChem: Any = None
try:
    from rdkit.Chem import AllChem as _rdkit_allchem

    AllChem = _rdkit_allchem
except (ImportError, AttributeError):
    logger.debug("RDKit AllChem optional import unavailable", exc_info=True)


def require_rdkit_chem(feature: str):
    if Chem is None:
        raise DependencyMissingError("rdkit", feature, _RDKIT_INSTALL_HINT)
    return Chem


def require_rdkit_allchem(feature: str):
    if AllChem is None:
        raise DependencyMissingError("rdkit", feature, _RDKIT_INSTALL_HINT)
    return AllChem


def parse_smiles_preserving_mapped_hs(smiles: str, *, feature: str) -> Any:
    """Parse *smiles* while keeping explicit atom-mapped hydrogens (e.g. ``[H:1]``)."""
    chem = require_rdkit_chem(feature)
    params = chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = chem.MolFromSmiles(smiles, params)
    if mol is None:
        return None
    if mol.GetNumAtoms() > 1:
        rm_params = chem.RemoveHsParameters()
        rm_params.removeMapped = False
        mol = chem.RemoveHs(mol, rm_params)
    return mol
