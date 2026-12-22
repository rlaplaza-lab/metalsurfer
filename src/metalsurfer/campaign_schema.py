"""YAML campaign schema parsing for the Python campaign API."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from ase import Atoms

from ._csv_coerce import parse_int_strict
from ._utils import require_unique_molecule_names
from .config import (
    _REMOVED_CONFIG_KEYS,
    AdsorptionConfig,
    _check_bool,
    _check_choice,
    _check_in_range,
    _check_positive,
    _format_unknown_key,
    _reject_unknown_keys,
    _validate_relaxation_settings,
    fold_bo_config,
    validate_site_generator_for_material,
)
from .placement._material import validate_material_type
from .result_paths import results_dir_for, validate_safe_path_label

CampaignKind = Literal["adsorption", "adsorption_bo", "saturation", "saturation_bo"]

_MAX_CAMPAIGN_YAML_BYTES = 10 * 1024 * 1024

_ROOT_KEYS = frozenset({"campaign", "surface_type", "substrate", "molecules", "config"})

_CONFIG_KEYS = frozenset(f.name for f in dataclasses.fields(AdsorptionConfig))

# Static copy of prepare_substrate keyword parameters (minus config/results_dir)
# so importing campaign_schema does not eagerly import surface_prep / torch / CUDA.
_SUBSTRATE_KEYS = frozenset(
    {
        "bulk_id",
        "miller_indices",
        "supercell",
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

    campaign: CampaignKind
    surface_type: str
    substrate: dict[str, Any]
    molecules: list[tuple[str, str]]
    config: AdsorptionConfig

    @property
    def results_dir(self) -> str:
        """Campaign results directory name."""
        return results_dir_for(self.surface_type).as_posix()


def _require_mapping(data: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    return data


_MOLECULE_KEYS = frozenset({"smiles", "name"})


def _parse_molecules(raw: Any) -> list[tuple[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("molecules must be a non-empty list")
    pairs: list[tuple[str, str]] = []
    for index, item in enumerate(raw):
        entry = _require_mapping(item, context=f"molecules[{index}]")
        _reject_unknown_keys(entry, _MOLECULE_KEYS, context=f"molecules[{index}]")
        smiles = entry.get("smiles")
        name = entry.get("name")
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError(f"molecules[{index}].smiles must be a non-empty string")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"molecules[{index}].name must be a non-empty string")
        safe_name = validate_safe_path_label(
            name, field_name=f"molecules[{index}].name"
        )
        pairs.append((smiles.strip(), safe_name))
    require_unique_molecule_names([name for _, name in pairs])
    return pairs


def _normalize_substrate(raw: Any) -> dict[str, Any]:
    substrate = dict(_require_mapping(raw, context="substrate"))
    _reject_unknown_keys(substrate, _SUBSTRATE_KEYS, context="substrate")
    for tuple_key in ("miller_indices", "supercell"):
        if tuple_key in substrate:
            value = substrate[tuple_key]
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise ValueError(f"substrate.{tuple_key} must be a 3-element list")
            ints: list[int] = []
            for i, v in enumerate(value):
                if isinstance(v, (str, bytes)) or not isinstance(v, (int, float)):
                    raise ValueError(
                        f"substrate.{tuple_key}[{i}] must be an exact integer, got {v!r}"
                    )
                try:
                    ints.append(parse_int_strict(v))
                except ValueError as exc:
                    raise ValueError(
                        f"substrate.{tuple_key}[{i}] must be an exact integer, "
                        f"got {v!r}"
                    ) from exc
            substrate[tuple_key] = tuple(ints)
    if "miller_indices" in substrate and not any(substrate["miller_indices"]):
        raise ValueError("substrate.miller_indices must not be (0, 0, 0)")
    if "supercell" in substrate and any(x <= 0 for x in substrate["supercell"]):
        raise ValueError(
            f"substrate.supercell entries must be positive, got {substrate['supercell']!r}"
        )
    for frac_key in ("alloy_fraction", "adatom_coverage"):
        if substrate.get(frac_key) is not None:
            _check_in_range(
                f"substrate.{frac_key}",
                substrate[frac_key],
                0.0,
                1.0,
                low_inclusive=True,
            )
    if substrate.get("top_layer_tolerance") is not None:
        _check_positive(
            "substrate.top_layer_tolerance", substrate["top_layer_tolerance"]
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
        if isinstance(fs, (str, bytes)) or not isinstance(fs, (list, tuple)):
            raise ValueError(
                "substrate.freeze_symbols must be a list of element symbols, "
                f"got {type(fs).__name__}"
            )
        if not all(isinstance(sym, str) and sym.strip() for sym in fs):
            raise ValueError(
                "substrate.freeze_symbols entries must be non-empty strings"
            )
    for bool_key in ("relax_top_layer", "enforce_top_layer_fraction"):
        if bool_key in substrate and substrate[bool_key] is not None:
            _check_bool(f"substrate.{bool_key}", substrate[bool_key])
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
            val = substrate[str_key]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"substrate.{str_key} must be a non-empty string when provided"
                )
            substrate[str_key] = val.strip()
    if "slab" in substrate and substrate["slab"] is not None:
        from .surface_prep._surfaces import Substrate

        slab_value = substrate["slab"]
        if not isinstance(slab_value, (Atoms, Substrate)):
            raise ValueError(
                "substrate.slab must be an ase.Atoms or Substrate instance "
                f"(got {type(slab_value).__name__}); use slab_file or bulk_id "
                "for file-/id-based substrates"
            )
    material_type = substrate.get("material_type")
    if not isinstance(material_type, str) or not material_type.strip():
        raise ValueError(
            "substrate.material_type is required; pass 'slab', 'nanoparticle', "
            "or 'porous'"
        )
    substrate["material_type"] = validate_material_type(material_type)
    if (
        substrate["material_type"] == "slab"
        and "supercell" in substrate
        and substrate["supercell"][2] != 1
    ):
        raise ValueError(
            "substrate.supercell[2] must be 1 for material_type='slab', "
            f"got {substrate['supercell']!r}"
        )
    if (
        substrate.get("alloy_fraction") is not None
        and float(substrate["alloy_fraction"]) > 0.0
        and substrate.get("alloy_guest") is None
    ):
        raise ValueError(
            "substrate.alloy_guest is required when substrate.alloy_fraction > 0"
        )
    if (
        substrate.get("adatom_coverage") is not None
        and float(substrate["adatom_coverage"]) > 0.0
        and substrate.get("adatom_symbol") is None
    ):
        raise ValueError(
            "substrate.adatom_symbol is required when substrate.adatom_coverage > 0"
        )
    return substrate


def _parse_campaign_kind(raw: Any) -> CampaignKind:
    allowed = get_args(CampaignKind)
    _check_choice("campaign", raw, allowed=allowed)
    return raw


def _format_config_unknown_key(key: str) -> str:
    removed = _REMOVED_CONFIG_KEYS.get(key)
    if removed is not None:
        version, note = removed
        return f"{key!r} (removed in {version}; {note})"
    return _format_unknown_key(key, _CONFIG_KEYS)


def _validate_config_keys(config_raw: dict[str, Any]) -> None:
    """Reject unknown ``config:`` keys with a helpful "did you mean" hint."""
    _reject_unknown_keys(
        config_raw,
        _CONFIG_KEYS,
        context="config",
        format_unknown=_format_config_unknown_key,
    )


def parse_campaign_dict(data: dict[str, Any]) -> CampaignDocument:
    """Validate a campaign mapping and return a :class:`CampaignDocument`.

    Parameters
    ----------
    data
        Campaign dictionary parsed from YAML or constructed in memory.
    """
    data = _require_mapping(data, context="campaign")
    _reject_unknown_keys(
        data,
        _ROOT_KEYS,
        context="campaign",
        suffix=f"Allowed root keys: {sorted(_ROOT_KEYS)}",
    )
    campaign = _parse_campaign_kind(data.get("campaign"))
    surface_type = data.get("surface_type")
    if not isinstance(surface_type, str) or not surface_type.strip():
        raise ValueError("surface_type must be a non-empty string")
    safe_surface_type = validate_safe_path_label(
        surface_type, field_name="surface_type"
    )

    substrate = _normalize_substrate(data.get("substrate", {}))
    sources = [
        substrate.get("bulk_id") is not None,
        substrate.get("slab_file") is not None,
        substrate.get("slab") is not None,
    ]
    if sum(sources) != 1:
        raise ValueError(
            "substrate must specify exactly one of bulk_id, slab_file, or slab"
        )

    molecules = _parse_molecules(data.get("molecules"))
    config_raw = data.get("config", {})
    if config_raw is None:
        config_raw = {}
    if not isinstance(config_raw, dict):
        raise ValueError("config must be a mapping when provided")
    if "material_type" in config_raw:
        raise ValueError(
            "material_type belongs under substrate, not config; "
            "pass substrate.material_type as 'slab', 'nanoparticle', or 'porous'"
        )
    _validate_config_keys(config_raw)
    config_payload = dict(config_raw)
    # Nested ``bo:`` / ``bo.transfer:`` only (flat ``bo_*`` keys are rejected).
    config_payload["bo"] = fold_bo_config(config_payload)
    config = AdsorptionConfig(**config_payload)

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
