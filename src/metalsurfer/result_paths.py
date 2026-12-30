"""Canonical results-directory and artifact-path helpers.

Writers and CSV row builders must agree on the layout under
``results_{surface_type}/``.
"""

from collections.abc import Iterable
from pathlib import Path

ADSORPTION_ENERGIES_DETAILED_CSV = "adsorption_energies_detailed.csv"
ADSORPTION_ENERGY_SUMMARY_CSV = "adsorption_energy_summary.csv"
SATURATION_SUMMARY_CSV = "saturation_summary.csv"
SATURATION_DETAILS_CSV = "saturation_details.csv"
SATURATION_PLACEMENTS_DETAILED_CSV = "saturation_placements_detailed.csv"
SATURATION_KEY_COLUMNS: tuple[str, str] = ("molecules", "molecule")
MAX_PATH_LABEL_BYTES: int = 200


def saturation_key_col(keys: Iterable[object]) -> str:
    """Return ``'molecules'`` when present in *keys*, else ``'molecule'``."""
    return "molecules" if "molecules" in keys else "molecule"


def validate_safe_path_label(value: object, *, field_name: str = "label") -> str:
    """Validate that *value* is a single safe path component with no traversal.

    Rejects empty strings, path separators, control characters, ``.`` / ``..``
    traversal tokens, and labels exceeding ``MAX_PATH_LABEL_BYTES`` (200 UTF-8
    bytes).

    Parameters
    ----------
    value
        Identifier used in a directory or file name (e.g. ``surface_type`` or
        ``molecule_name``).
    field_name
        Label used in error messages.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    cleaned = value.strip()
    if (
        "/" in cleaned
        or "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
        or ".." in cleaned
        or cleaned == "."
    ):
        raise ValueError(
            f"{field_name} must not contain path separators, control characters, "
            f"or '..' traversal tokens; got {value!r}"
        )
    encoded_len = len(cleaned.encode("utf-8"))
    if encoded_len > MAX_PATH_LABEL_BYTES:
        raise ValueError(
            f"{field_name} exceeds maximum UTF-8 byte length "
            f"({MAX_PATH_LABEL_BYTES} bytes); got {encoded_len} bytes"
        )
    return cleaned


def results_dir_or_manual(surface_type: str | None) -> Path:
    """Return ``results_{surface_type}``, or ``results_manual`` when unset."""
    return results_dir_for("manual" if surface_type is None else surface_type)


def results_dir_for(surface_type: str) -> Path:
    """Return ``results_{surface_type}/`` for a campaign *surface_type* label.

    Parameters
    ----------
    surface_type
        Campaign surface type label.
    """
    safe = validate_safe_path_label(surface_type, field_name="surface_type")
    return Path(f"results_{safe}")


def molecule_all_xyz_dir(results_dir: Path | str, molecule_name: str) -> Path:
    """Directory for full-slab XYZ of all placements of *molecule_name*."""
    safe = validate_safe_path_label(molecule_name, field_name="molecule_name")
    return Path(results_dir) / "xyz_structures" / f"{safe}_all"


def molecule_adsorbate_only_dir(results_dir: Path | str, molecule_name: str) -> Path:
    """Directory for adsorbate-only XYZ of all placements of *molecule_name*."""
    safe = validate_safe_path_label(molecule_name, field_name="molecule_name")
    return Path(results_dir) / "xyz_structures" / f"{safe}_adsorbate_only"


def molecule_all_vasp_dir(results_dir: Path | str, molecule_name: str) -> Path:
    """Directory for VASP inputs of all placements of *molecule_name*."""
    safe = validate_safe_path_label(molecule_name, field_name="molecule_name")
    return Path(results_dir) / "vasp_inputs" / f"{safe}_all"


def saturation_xyz_dir(results_dir: Path | str, label: str) -> Path:
    """Directory for saturation XYZ under *label* (molecule or combo)."""
    safe = validate_safe_path_label(label, field_name="saturation_label")
    return Path(results_dir) / "xyz_structures" / f"{safe}_saturation"


def saturation_vasp_dir(results_dir: Path | str, label: str) -> Path:
    """Directory for saturation VASP inputs under *label* (molecule or combo)."""
    safe = validate_safe_path_label(label, field_name="saturation_label")
    return Path(results_dir) / "vasp_inputs" / f"{safe}_saturation"


def conformer_xyz_name(pid: int) -> str:
    """Leaf filename for a full-slab placement XYZ."""
    return f"conformer_{pid:03d}.xyz"


def conformer_adsorbate_xyz_name(pid: int) -> str:
    """Leaf filename for an adsorbate-only placement XYZ."""
    return f"conformer_{pid:03d}_adsorbate.xyz"


def conformer_dir_name(pid: int) -> str:
    """Leaf directory name for one placement's VASP inputs."""
    return f"conformer_{pid:03d}"


def conformer_poscar_relpath(pid: int) -> Path:
    """Relative ``conformer_{pid:03d}/POSCAR`` under a VASP parent."""
    return Path(conformer_dir_name(pid)) / "POSCAR"


def step_placements_dirname(step: int) -> str:
    """Directory name for all placements written at one saturation step."""
    return f"step_{step:03d}_placements"


FINAL_SATURATED_SLAB_XYZ = "final_saturated_slab.xyz"
