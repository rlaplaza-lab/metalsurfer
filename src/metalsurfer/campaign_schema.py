"""YAML campaign schema parsing for the Python campaign API."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from ase import Atoms

from ._utils import require_unique_molecule_names
from .config import (
    AdsorptionConfig,
    _check_bool,
    _check_choice,
    _check_non_empty_str,
    _check_non_negative_int,
    _reject_unknown_keys,
    _require_mapping,
    _validate_miller_and_supercell,
    _validate_relaxation_settings,
    _validate_substrate_prep_options,
    validate_site_generator_for_material,
)
from .placement._material import validate_material_type
from .result_paths import results_dir_for, validate_safe_path_label

CampaignKind = Literal["adsorption", "adsorption_bo", "saturation", "saturation_bo"]

_MAX_CAMPAIGN_YAML_BYTES = 10 * 1024 * 1024

_ROOT_KEYS = frozenset({"campaign", "surface_type", "substrate", "molecules", "config"})

# Static copy of prepare_substrate keyword parameters (minus config/results_dir)
# so importing campaign_schema does not eagerly import surface_prep / torch / CUDA.
_SUBSTRATE_KEYS = frozenset(
    {
        "bulk_id",
        "miller_indices",
        "supercell",
        "termination_index",
        "slab_file",
        "slab",
        "alloy_host",
        "alloy_guest",
        "alloy_fraction",
        "enforce_top_layer_fraction",
        "adatom_symbol",
        "adatom_coverage",
        "material_type",
        "align",
        "slab_relaxation_mode",
        "slab_relaxation_optimizer",
        "slab_relaxation_fmax",
        "slab_relaxation_steps",
        "adatom_relaxation_mode",
        "adatom_relaxation_optimizer",
        "adatom_relaxation_fmax",
        "adatom_relaxation_steps",
        "relax_top_layer",
        "freeze_symbols",
        "top_layer_tolerance",
    }
)


@dataclass(frozen=True)
class CampaignDocument:
    """Parsed campaign YAML ready for substrate prep and run_* dispatch."""

    __hash__ = None  # type: ignore[assignment]

    campaign: CampaignKind
    surface_type: str
    substrate: dict[str, Any]
    molecules: list[tuple[str, str]]
    config: AdsorptionConfig

    @property
    def results_dir(self) -> str:
        """Campaign results directory name."""
        return results_dir_for(self.surface_type).as_posix()


_MOLECULE_KEYS = frozenset({"smiles", "name"})


def _parse_molecules(raw: Any) -> list[tuple[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("molecules must be a non-empty list")
    pairs: list[tuple[str, str]] = []
    for index, item in enumerate(raw):
        entry = _require_mapping(item, context=f"molecules[{index}]")
        _reject_unknown_keys(entry, _MOLECULE_KEYS, context=f"molecules[{index}]")
        smiles = _check_non_empty_str(f"molecules[{index}].smiles", entry.get("smiles"))
        safe_name = validate_safe_path_label(
            entry.get("name"),
            field_name=f"molecules[{index}].name",
        )
        pairs.append((smiles, safe_name))
    require_unique_molecule_names([name for _, name in pairs])
    return pairs


def _normalize_substrate(raw: Any) -> dict[str, Any]:
    substrate = dict(_require_mapping(raw, context="substrate"))
    _reject_unknown_keys(substrate, _SUBSTRATE_KEYS, context="substrate")
    material_type = substrate.get("material_type")
    if not isinstance(material_type, str) or not material_type.strip():
        raise ValueError(
            "substrate.material_type is required; pass 'slab', 'nanoparticle', "
            "or 'porous'"
        )
    substrate["material_type"] = validate_material_type(material_type)
    miller_tuple, supercell_tuple = _validate_miller_and_supercell(
        substrate.get("miller_indices"),
        substrate.get("supercell"),
        material_type=substrate["material_type"],
        prefix="substrate.",
        allow_integral_float=True,
    )
    if miller_tuple is not None:
        substrate["miller_indices"] = miller_tuple
    else:
        substrate.pop("miller_indices", None)
    if supercell_tuple is not None:
        substrate["supercell"] = supercell_tuple
    else:
        substrate.pop("supercell", None)
    if "termination_index" in substrate:
        substrate["termination_index"] = _check_non_negative_int(
            "substrate.termination_index", substrate["termination_index"]
        )
    for prefix in ("slab_relaxation", "adatom_relaxation"):
        _validate_relaxation_settings(
            substrate.get(f"{prefix}_mode"),
            substrate.get(f"{prefix}_optimizer"),
            substrate.get(f"{prefix}_fmax"),
            substrate.get(f"{prefix}_steps"),
            prefix=f"substrate.{prefix}_",
        )
    if substrate.get("freeze_symbols") is not None:
        fs = substrate["freeze_symbols"]
        if not isinstance(fs, (list, tuple)):
            raise ValueError(
                "substrate.freeze_symbols must be a list of element symbols, "
                f"got {type(fs).__name__}"
            )
        if not all(isinstance(sym, str) and sym.strip() for sym in fs):
            raise ValueError(
                "substrate.freeze_symbols entries must be non-empty strings"
            )
        substrate["freeze_symbols"] = [sym.strip() for sym in fs]
    if "align" in substrate and substrate["align"] is not None:
        _check_bool("substrate.align", substrate["align"])
    for str_key in (
        "bulk_id",
        "slab_file",
        "alloy_host",
        "alloy_guest",
        "adatom_symbol",
    ):
        if str_key in substrate and substrate[str_key] is not None:
            substrate[str_key] = _check_non_empty_str(
                f"substrate.{str_key}", substrate[str_key], suffix="when provided"
            )
    if "slab" in substrate and substrate["slab"] is not None:
        from .surface_prep._surfaces import Substrate

        slab_value = substrate["slab"]
        if not isinstance(slab_value, (Atoms, Substrate)):
            raise ValueError(
                "substrate.slab must be an ase.Atoms or Substrate instance "
                f"(got {type(slab_value).__name__}); use slab_file or bulk_id "
                "for file-/id-based substrates"
            )
    return substrate


def _parse_campaign_kind(raw: Any) -> CampaignKind:
    allowed = get_args(CampaignKind)
    _check_choice("campaign", raw, allowed=allowed)
    return raw


def parse_campaign_dict(data: Mapping[str, Any]) -> CampaignDocument:
    """Validate a campaign mapping and return a :class:`CampaignDocument`.

    Parameters
    ----------
    data
        Campaign dictionary parsed from YAML or constructed in memory.
    """
    mapping = _require_mapping(data, context="campaign")
    _reject_unknown_keys(
        mapping,
        _ROOT_KEYS,
        context="campaign",
        suffix=f"Allowed root keys: {sorted(_ROOT_KEYS)}",
    )
    campaign = _parse_campaign_kind(mapping.get("campaign"))
    safe_surface_type = validate_safe_path_label(
        mapping.get("surface_type"),
        field_name="surface_type",
    )

    substrate = _normalize_substrate(mapping.get("substrate", {}))

    molecules = _parse_molecules(mapping.get("molecules"))
    raw_cfg = mapping.get("config")
    config_raw = (
        {} if raw_cfg is None else dict(_require_mapping(raw_cfg, context="config"))
    )
    if "material_type" in config_raw:
        raise ValueError(
            "material_type belongs under substrate, not config; "
            "pass substrate.material_type as 'slab', 'nanoparticle', or 'porous'"
        )
    # Nested ``bo:`` / ``bo.transfer:`` only (flat ``bo_*`` keys are rejected).
    config = AdsorptionConfig.from_dict(config_raw)

    _validate_substrate_prep_options(
        material_type=substrate["material_type"],
        bulk_id=substrate.get("bulk_id"),
        slab_file=substrate.get("slab_file"),
        slab=substrate.get("slab"),
        miller_indices=substrate.get("miller_indices"),
        supercell=substrate.get("supercell"),
        termination_index=substrate.get("termination_index", 0),
        alloy_fraction=substrate.get("alloy_fraction", 0.0),
        alloy_guest=substrate.get("alloy_guest"),
        enforce_top_layer_fraction=substrate.get("enforce_top_layer_fraction", False),
        adatom_coverage=substrate.get("adatom_coverage", 0.0),
        adatom_symbol=substrate.get("adatom_symbol"),
        top_layer_tolerance=substrate.get("top_layer_tolerance"),
        slab_relaxation_mode=(
            substrate.get("slab_relaxation_mode") or config.slab_relaxation_mode
        ),
        adatom_relaxation_mode=(
            substrate.get("adatom_relaxation_mode") or config.slab_relaxation_mode
        ),
        freeze_symbols=substrate.get("freeze_symbols"),
        relax_top_layer=substrate.get("relax_top_layer", False),
        prefix="substrate.",
    )
    validate_site_generator_for_material(
        config.site_generator, substrate["material_type"]
    )
    if config.saturation_activities is not None and len(
        config.saturation_activities
    ) != len(molecules):
        raise ValueError(
            f"saturation_activities length {len(config.saturation_activities)} "
            f"does not match molecule count {len(molecules)}"
        )
    if isinstance(config.saturation_omega_shift, tuple) and len(
        config.saturation_omega_shift
    ) != len(molecules):
        raise ValueError(
            f"saturation_omega_shift length {len(config.saturation_omega_shift)} "
            f"does not match molecule count {len(molecules)}"
        )
    if (
        campaign == "saturation_bo"
        and config.multi_molecule_saturation
        and len(molecules) > 1
        and config.saturation_molecules_per_step > 1
    ):
        raise ValueError(
            "saturation_bo does not support multi_molecule_saturation with "
            "saturation_molecules_per_step > 1"
        )

    return CampaignDocument(
        campaign=campaign,
        surface_type=safe_surface_type,
        substrate=substrate,
        molecules=molecules,
        config=config,
    )


def load_campaign_yaml(path: str | Path) -> CampaignDocument:
    """Load and validate a campaign YAML file.

    Parameters
    ----------
    path
        Path to the YAML campaign file.
    """
    yaml_path = Path(path)
    try:
        file_size = yaml_path.stat().st_size
        if file_size > _MAX_CAMPAIGN_YAML_BYTES:
            raise ValueError(
                f"Campaign file {yaml_path} exceeds maximum allowed size "
                f"({_MAX_CAMPAIGN_YAML_BYTES} bytes)"
            )
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Campaign file not found: {yaml_path}") from exc
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read campaign file {yaml_path}: {exc}") from exc
    if raw is None:
        raise ValueError(f"Campaign file is empty: {yaml_path}")
    return parse_campaign_dict(_require_mapping(raw, context="campaign root"))
