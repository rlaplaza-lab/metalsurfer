"""Typed domain models for adsorption screening results."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, assert_never, cast, get_args

import numpy as np
from ase import Atoms

from ._csv_coerce import (
    float_or_none as _row_float_or_none,
)
from ._csv_coerce import (
    int_or_none as _row_int_or_none,
)
from ._csv_coerce import (
    is_missing as _row_is_missing,
)
from ._csv_coerce import (
    parse_bool_strict as _row_parse_bool_strict,
)
from ._csv_coerce import (
    parse_float_strict as _row_parse_float_strict,
)
from ._csv_coerce import (
    parse_fragment_positions as _row_parse_fragment_positions,
)
from ._csv_coerce import (
    parse_int_strict as _row_parse_int_strict,
)
from ._csv_coerce import (
    require_row_value as _require_row_value,
)
from ._utils import cell_has_volume, require_real
from .reporting import (
    FailureSummary,
)
from .reporting import (
    format_failures_by_molecule as _format_failures_by_molecule,
)
from .reporting import (
    format_results_saved_line as _format_results_saved_line,
)
from .reporting import (
    format_saturation_completion as _format_saturation_completion,
)
from .result_paths import (
    conformer_poscar_relpath,
    conformer_xyz_name,
    molecule_all_vasp_dir,
    molecule_all_xyz_dir,
    saturation_vasp_dir,
    saturation_xyz_dir,
    step_placements_dirname,
    validate_safe_path_label,
)

OrientationType = Literal["parallel", "EN-down", "vertical", "round", "dissociative"]
_VALID_ORIENTATION_TYPES: frozenset[str] = frozenset(get_args(OrientationType))


def _coerce_orientation_type(raw: Any) -> OrientationType:
    val = str(raw)
    if val not in _VALID_ORIENTATION_TYPES:
        raise ValueError(
            f"Unknown orientation_type {val!r}; expected one of "
            f"{sorted(_VALID_ORIENTATION_TYPES)}"
        )
    return cast(OrientationType, val)


@dataclass
class ReferenceEnergies:
    """Clean-slab and isolated-molecule reference energies (eV)."""

    slab_energy: float
    molecule_energies: dict[str, float] = field(default_factory=dict)
    # Pre–isolated-opt conformer packs keyed by molecule name (placement reuse).
    conformer_packs: dict[str, tuple[list[Atoms], list[float]]] = field(
        default_factory=dict
    )

    def get_molecule_energy(self, molecule_name: str) -> float | None:
        """Return the reference energy for a molecule, if known.

        Parameters
        ----------
        molecule_name
            Name of the molecule to look up.

        Returns
        -------
        float or None
        """
        return self.molecule_energies.get(molecule_name)

    def get_conformer_pack(
        self, molecule_name: str
    ) -> tuple[list[Atoms], list[float]] | None:
        """Return the cached pre-opt conformer pack for *molecule_name*, if any."""
        return self.conformer_packs.get(molecule_name)


@dataclass
class PlacementSpec:
    """Input to placement generator; fully deterministic."""

    conformer_index: int
    orientation_type: OrientationType
    face_flip: bool
    en_atom_index: int | None
    site_index: int  # -1 for random
    site_type: str | None  # "atop", "bridge", "hollow", or None for random
    tilt_deg: float
    azimuth_deg: float
    azimuth_in_plane_deg: float
    z_fraction: float  # 0-1; maps to z_base_lo..z_base_hi
    placement_index: int


@dataclass
class PlacementPose:
    """Universal pose parameters for deterministic placement generation."""

    conformer_index: int
    site_index: int
    site_type: str | None
    placement_index: int
    quat_w: float
    quat_x: float
    quat_y: float
    quat_z: float
    x_abs: float
    y_abs: float
    z_fraction: float
    z_abs: float
    orientation_type: OrientationType | None = None
    face_flip: bool = False
    en_atom_index: int | None = None
    tilt_deg: float = 0.0
    azimuth_deg: float = 0.0
    azimuth_in_plane_deg: float = 0.0

    def __post_init__(self) -> None:
        """Validate that ``z_abs`` is a finite float."""
        val = require_real("PlacementPose.z_abs", self.z_abs)
        if not math.isfinite(val):
            raise ValueError(
                f"PlacementPose.z_abs must be a finite float, got {self.z_abs!r}"
            )
        self.z_abs = val


# In-memory attribute name -> rich CSV column (pre-relax provenance only).
INITIAL_PROVENANCE_COLUMN_MAP: dict[str, str] = {
    "orientation_type": "initial_orientation_type",
    "face_flip": "initial_face_flip",
    "en_atom_index": "initial_en_atom_index",
    "site_index": "initial_site_index",
    "site_type": "initial_site_type",
    "tilt_deg": "initial_tilt_deg",
    "azimuth_deg": "initial_azimuth_deg",
    "azimuth_in_plane_deg": "initial_azimuth_in_plane_deg",
    "z_fraction": "initial_z_fraction",
    "z_offset": "initial_z_offset",
    "surface_ref_z_abs": "initial_surface_ref_z_abs",
    "x": "initial_x",
    "y": "initial_y",
    "shape": "initial_shape",
    "slab_indices": "initial_slab_indices",
    "placement_mode_resolved": "initial_placement_mode_resolved",
    "site_source": "initial_site_source",
    "site_reference_frame": "initial_site_reference_frame",
    "site_xy_frac_a": "initial_site_xy_frac_a",
    "site_xy_frac_b": "initial_site_xy_frac_b",
    "fragment_positions": "initial_fragment_positions",
}


_INITIAL_PROVENANCE_COLUMN_SET: frozenset[str] = frozenset(
    INITIAL_PROVENANCE_COLUMN_MAP.values()
)


def provenance_export_fields(values: Mapping[str, Any]) -> dict[str, Any]:
    """Map in-memory provenance attrs to ``initial_*`` CSV columns.

    Parameters
    ----------
    values
        In-memory provenance attribute mapping.
    """
    row: dict[str, Any] = {}
    for attr, export_name in INITIAL_PROVENANCE_COLUMN_MAP.items():
        val = values[attr]
        if attr == "slab_indices":
            if val is None:
                row[export_name] = None
            elif len(val) == 0:
                row[export_name] = "[]"
            else:
                row[export_name] = ",".join(str(i) for i in val)
        elif attr == "fragment_positions":
            row[export_name] = json.dumps(list(val)) if val is not None else None
        else:
            row[export_name] = val
    return row


def _row_has_initial_columns(row: Mapping[str, Any]) -> bool:
    return any(
        key in _INITIAL_PROVENANCE_COLUMN_SET and not _row_is_missing(val)
        for key, val in row.items()
    )


def _initial_cell(row: Mapping[str, Any], attr: str) -> Any:
    return row[INITIAL_PROVENANCE_COLUMN_MAP[attr]]


def _require_initial(row: Mapping[str, Any], attr: str) -> Any:
    return _require_row_value(row, INITIAL_PROVENANCE_COLUMN_MAP[attr])


def _coerce_slab_indices(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_row_parse_int_strict(x) for x in value)
    if _row_is_missing(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        return (_row_parse_int_strict(value),)
    text = str(value).strip()
    if text == "[]":
        return ()
    return tuple(_row_parse_int_strict(x) for x in text.split(","))


def _coerce_site_type(value: Any) -> str | None:
    return None if _row_is_missing(value) else str(value)


_LEAN_POSE_COLUMNS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("conformer_index", _row_parse_int_strict),
    ("x_abs", _row_parse_float_strict),
    ("y_abs", _row_parse_float_strict),
    ("z_abs", _row_parse_float_strict),
    ("surface_ref_z_abs", _row_parse_float_strict),
    ("quat_w", _row_parse_float_strict),
    ("quat_x", _row_parse_float_strict),
    ("quat_y", _row_parse_float_strict),
    ("quat_z", _row_parse_float_strict),
)

# Lean-row placeholders for fields without a dataclass default (or whose lean
# placeholder differs from it); every other default is derived from
# ``PlacementDescriptor`` into ``_RESOLVED_LEAN_PLACEHOLDERS``.
_LEAN_PLACEHOLDER_DEFAULTS: dict[str, Any] = {
    "orientation_type": "round",
    "face_flip": False,
    "en_atom_index": None,
    "site_index": -1,
    "site_type": None,
    "tilt_deg": 0.0,
    "azimuth_deg": 0.0,
    "azimuth_in_plane_deg": 0.0,
    "z_fraction": 0.5,
    "x": 0.0,
    "y": 0.0,
    "z_offset": 0.0,
}

_RICH_FIELD_COERCERS: dict[str, Callable[[Mapping[str, Any]], Any]] = {
    "orientation_type": lambda row: _coerce_orientation_type(
        _require_initial(row, "orientation_type")
    ),
    "face_flip": lambda row: _row_parse_bool_strict(_require_initial(row, "face_flip")),
    "en_atom_index": lambda row: _row_int_or_none(_initial_cell(row, "en_atom_index")),
    "site_index": lambda row: _row_parse_int_strict(
        _require_initial(row, "site_index")
    ),
    "site_type": lambda row: _coerce_site_type(_initial_cell(row, "site_type")),
    "tilt_deg": lambda row: _row_parse_float_strict(_require_initial(row, "tilt_deg")),
    "azimuth_deg": lambda row: _row_parse_float_strict(
        _require_initial(row, "azimuth_deg")
    ),
    "azimuth_in_plane_deg": lambda row: _row_parse_float_strict(
        _require_initial(row, "azimuth_in_plane_deg")
    ),
    "z_fraction": lambda row: _row_parse_float_strict(
        _require_initial(row, "z_fraction")
    ),
    "x": lambda row: _row_parse_float_strict(_require_initial(row, "x")),
    "y": lambda row: _row_parse_float_strict(_require_initial(row, "y")),
    "z_offset": lambda row: _row_parse_float_strict(_require_initial(row, "z_offset")),
    "surface_ref_z_abs": lambda row: _row_parse_float_strict(
        _require_initial(row, "surface_ref_z_abs")
    ),
    "shape": lambda row: str(_require_initial(row, "shape")),
    "slab_indices": lambda row: _coerce_slab_indices(
        _initial_cell(row, "slab_indices")
    ),
    "placement_mode_resolved": lambda row: str(
        _require_initial(row, "placement_mode_resolved")
    ),
    "site_source": lambda row: str(_require_initial(row, "site_source")),
    "site_reference_frame": lambda row: str(
        _require_initial(row, "site_reference_frame")
    ),
    "site_xy_frac_a": lambda row: _row_float_or_none(
        _initial_cell(row, "site_xy_frac_a")
    ),
    "site_xy_frac_b": lambda row: _row_float_or_none(
        _initial_cell(row, "site_xy_frac_b")
    ),
    "fragment_positions": lambda row: _row_parse_fragment_positions(
        _initial_cell(row, "fragment_positions")
    ),
}


@dataclass
class PlacementDescriptor:
    """Initial (pre-relax) placement: spec fields + resolved absolute pose.

    Absolute pose (``x_abs`` / ``y_abs`` / ``z_abs`` + quaternion) plus
    ``conformer_index`` is the ML/BO feature geometry — the same ingredients
    :func:`~metalsurfer.ml.features.placement_pose_from_features` maps back to
    a :class:`PlacementPose` for molecular replay. Site/orientation fields are
    enumeration provenance for the *initial* placement; adsorbates may move
    during relaxation. Post-relax geometry lives in on-disk structures, not
    these fields.
    """

    conformer_index: int
    orientation_type: OrientationType
    face_flip: bool
    en_atom_index: int | None
    site_index: int
    site_type: str | None
    tilt_deg: float
    azimuth_deg: float
    azimuth_in_plane_deg: float
    z_fraction: float
    placement_index: int
    x: float
    y: float
    z_offset: float
    x_abs: float | None = None
    y_abs: float | None = None
    surface_ref_z_abs: float | None = None
    z_abs: float | None = None
    shape: str = "round"  # "linear", "flat", "round"
    slab_indices: tuple[int, ...] | None = None  # Surface atom indices for traceability
    placement_mode_resolved: str = "no_sites"
    site_source: str = "no_sites"
    site_reference_frame: str = "global_top_layer"
    site_xy_frac_a: float | None = None  # wrapped crystal fractional a of the COM
    site_xy_frac_b: float | None = None  # wrapped crystal fractional b of the COM
    quat_w: float | None = None
    quat_x: float | None = None
    quat_y: float | None = None
    quat_z: float | None = None
    # Absolute fragment atom positions for multi-site (dissociative) replay only.
    # Exported only when include_provenance=True (as initial_fragment_positions).
    fragment_positions: tuple[tuple[float, float, float], ...] | None = None

    def to_row(self, *, include_provenance: bool = False) -> dict[str, Any]:
        """Convert descriptor fields to a flat row for tabular exports.

        Lean default: ML feature geometry only. Rich mode adds ``initial_*``
        pre-relax provenance columns (see ``INITIAL_PROVENANCE_COLUMN_MAP``).

        Parameters
        ----------
        include_provenance
            If True, include pre-relax provenance columns.
        """
        if (
            self.x_abs is None
            or self.y_abs is None
            or self.z_abs is None
            or self.surface_ref_z_abs is None
            or self.quat_w is None
            or self.quat_x is None
            or self.quat_y is None
            or self.quat_z is None
        ):
            raise ValueError(
                "PlacementDescriptor.to_row requires absolute pose "
                "(x_abs/y_abs/z_abs/surface_ref_z_abs) and quaternion components"
            )
        row: dict[str, Any] = {
            "conformer_index": self.conformer_index,
            "x_abs": self.x_abs,
            "y_abs": self.y_abs,
            "z_abs": self.z_abs,
            "surface_ref_z_abs": self.surface_ref_z_abs,
            "quat_w": float(self.quat_w),
            "quat_x": float(self.quat_x),
            "quat_y": float(self.quat_y),
            "quat_z": float(self.quat_z),
        }
        if include_provenance:
            prov_vals = {
                attr: getattr(self, attr) for attr in INITIAL_PROVENANCE_COLUMN_MAP
            }
            row.update(provenance_export_fields(prov_vals))
        return row

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
        *,
        placement_index: int | None = None,
    ) -> PlacementDescriptor:
        """Inflate a descriptor from lean or rich (``initial_*``) flat CSV/dict rows.

        Lean rows require pose feature columns only. Rich rows (any ``initial_*``)
        require the full ``initial_*`` provenance set.

        Parameters
        ----------
        row
            Flat dict or CSV row with descriptor fields.
        placement_index
            Optional placement index to override the row value.
        """
        pose = {
            name: coerce(_require_row_value(row, name))
            for name, coerce in _LEAN_POSE_COLUMNS
        }
        if placement_index is not None:
            pid = _row_parse_int_strict(placement_index)
        elif "placement_id" in row and not _row_is_missing(row["placement_id"]):
            pid = _row_parse_int_strict(row["placement_id"])
        elif "placement_index" in row and not _row_is_missing(row["placement_index"]):
            pid = _row_parse_int_strict(row["placement_index"])
        else:
            raise ValueError(
                "PlacementDescriptor.from_row requires placement_index=... "
                "or a 'placement_id'/'placement_index' column"
            )

        if not _row_has_initial_columns(row):
            values = dict(_RESOLVED_LEAN_PLACEHOLDERS)
            values.update(pose)
            values["placement_index"] = pid
            return cls(**values)

        missing_initial = [
            col for col in INITIAL_PROVENANCE_COLUMN_MAP.values() if col not in row
        ]
        if missing_initial:
            raise ValueError(
                "Rich CSV row missing initial_* provenance columns: "
                + ", ".join(sorted(missing_initial))
            )

        # Lean pose columns stay authoritative except surface_ref_z_abs, which
        # the rich provenance block overrides (matches the original behavior).
        values = {
            name: value for name, value in pose.items() if name != "surface_ref_z_abs"
        }
        values["placement_index"] = pid
        for f in fields(cls):
            if f.name in values:
                continue
            coercer = _RICH_FIELD_COERCERS.get(f.name)
            if coercer is None:
                raise ValueError(
                    f"no rich-row coercer for PlacementDescriptor field {f.name!r}"
                )
            values[f.name] = coercer(row)
        return cls(**values)


_RESOLVED_LEAN_PLACEHOLDERS: dict[str, Any] = {
    **{
        f.name: f.default
        for f in fields(PlacementDescriptor)
        if f.default is not MISSING
    },
    **_LEAN_PLACEHOLDER_DEFAULTS,
}


@dataclass
class ScreeningResult:
    """Single validated placement after optimisation and filtering.

    For joint n-tuplet configs, ``energy_adslab`` / ``energy_adsorbate`` are
    composite totals and ``energy_adsorption`` is per molecule
    (``E_ads_total / n``); see ``workflow/composite.py``.
    """

    molecule: str
    placement_id: int  # Same as placement_descriptor.placement_index
    energy_adslab: float
    energy_slab: float
    energy_adsorbate: float
    energy_adsorption: float
    atoms: Atoms
    slab_size: int
    distance: float  # Post-relax min adsorbate–surface distance (Å)
    placement_descriptor: PlacementDescriptor
    converged: bool = True
    pack_size: int = 1

    def to_row(
        self,
        *,
        xyz_path: str | None = None,
        poscar_path: str | None = None,
        context_row: Mapping[str, Any] | None = None,
        include_provenance: bool = False,
    ) -> dict[str, Any]:
        """Return a flat row for CSV/dataframe export.

        Parameters
        ----------
        xyz_path
            Optional path to the XYZ structure file.
        poscar_path
            Optional path to the POSCAR file.
        context_row
            Optional extra context fields to merge into the row.
        include_provenance
            If True, include pre-relax provenance columns.
        """
        row: dict[str, Any] = {
            "molecule": self.molecule,
            "placement_id": self.placement_id,
            "energy_adslab": self.energy_adslab,
            "energy_slab": self.energy_slab,
            "energy_adsorbate": self.energy_adsorbate,
            "energy_adsorption": self.energy_adsorption,
            "distance": self.distance,
            "converged": self.converged,
            "pack_size": self.pack_size,
        }
        if xyz_path is not None:
            row["xyz_path"] = xyz_path
        if poscar_path is not None:
            row["poscar_path"] = poscar_path
        row.update(
            self.placement_descriptor.to_row(include_provenance=include_provenance)
        )
        if context_row:
            row.update(dict(context_row))
        return row


@dataclass
class MoleculeSummary:
    """Aggregate adsorption-energy statistics for one molecule."""

    molecule: str
    n_configurations: int
    e_ads_min: float
    e_ads_max: float
    e_ads_mean: float
    e_ads_std: float
    e_ads_median: float
    best_placement_id: int
    e_ads_best: float


def build_molecule_summary(
    molecule_name: str,
    results: list[ScreeningResult],
) -> MoleculeSummary:
    """Compute aggregate statistics for a set of screening results.

    Parameters
    ----------
    molecule_name
        Name of the molecule.
    results
        List of screening results for the molecule.
    """
    if not results:
        raise ValueError("Cannot build molecule summary from empty results")
    arr = np.asarray([r.energy_adsorption for r in results], dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Cannot build molecule summary for {molecule_name!r}: "
            "energy_adsorption values must all be finite"
        )
    best_idx = int(np.argmin(arr))
    return MoleculeSummary(
        molecule=molecule_name,
        n_configurations=len(results),
        e_ads_min=float(arr.min()),
        e_ads_max=float(arr.max()),
        e_ads_mean=float(arr.mean()),
        e_ads_std=float(arr.std()),
        e_ads_median=float(np.median(arr)),
        best_placement_id=results[best_idx].placement_id,
        e_ads_best=results[best_idx].energy_adsorption,
    )


def _flatten_step_run(
    step_name: str,
    step_results: list[ScreeningResult],
) -> ScreeningRunResult | None:
    """Build one screening-like run for a saturation step, or ``None`` if empty."""
    if not step_results:
        return None
    return ScreeningRunResult(
        molecule=step_name,
        results=step_results,
        summary=build_molecule_summary(step_name, step_results),
    )


@dataclass
class ScreeningRunResult:
    """All results for a single molecule within a screening run."""

    molecule: str
    results: list[ScreeningResult]
    summary: MoleculeSummary | None = None

    def to_rows(
        self,
        *,
        results_dir: str | Path | None = None,
        context_row: Mapping[str, Any] | None = None,
        write_vasp_inputs: bool = False,
        include_provenance: bool = False,
    ) -> list[dict[str, Any]]:
        """Flatten all placements for this molecule into detailed rows.

        Parameters
        ----------
        results_dir
            Optional base directory used to format structure path strings
            (no files are written).
        context_row
            Optional extra context fields to merge into each row.
        write_vasp_inputs
            If True, include formatted ``poscar_path`` strings for periodic
            placements (no files are written).
        include_provenance
            If True, include pre-relax provenance columns.
        """
        xyz_dir: Path | None = None
        vasp_dir: Path | None = None
        if results_dir is not None:
            base = Path(results_dir)
            xyz_dir = molecule_all_xyz_dir(base, self.molecule)
            if write_vasp_inputs:
                vasp_dir = molecule_all_vasp_dir(base, self.molecule)

        return _placement_rows_for_results(
            self.results,
            step=None,
            step_xyz=xyz_dir,
            step_vasp=vasp_dir,
            context_row=context_row,
            include_provenance=include_provenance,
            extra={"molecule": self.molecule},
        )

    def to_summary_row(
        self,
        *,
        context_row: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Return one summary row for this molecule.

        Parameters
        ----------
        context_row
            Optional computation-context row from which ``schema_version`` and
            ``context_hash`` are copied when present.
        """
        if self.summary is None:
            return None
        s = self.summary
        row: dict[str, Any] = {
            "molecule": s.molecule,
            "n_configurations": s.n_configurations,
            "E_ads_min": s.e_ads_min,
            "E_ads_max": s.e_ads_max,
            "E_ads_mean": s.e_ads_mean,
            "E_ads_std": s.e_ads_std,
            "E_ads_median": s.e_ads_median,
            "best_placement_id": s.best_placement_id,
            "E_ads_best": s.e_ads_best,
        }
        if context_row is not None:
            for key in ("schema_version", "context_hash"):
                if key in context_row:
                    row[key] = context_row[key]
        return row


@dataclass
class BOTransferInfo:
    """Typed BO transfer bookkeeping written by Bayesian saturation steps."""

    transfer_used: bool = False
    transfer_disabled_reason: str | None = None
    transfer_bad_rounds: int = 0
    transfer_last_mae_delta: float | None = None
    transfer_weight_share: float = 0.0
    oof_failed_rounds: int = 0

    def to_saturation_columns(self) -> dict[str, Any]:
        """Flatten to stable ``bo_transfer_*`` and ``bo_oof_*`` CSV column names."""
        return {
            "bo_transfer_used": self.transfer_used,
            "bo_transfer_disabled_reason": self.transfer_disabled_reason,
            "bo_transfer_weight_share": self.transfer_weight_share,
            "bo_transfer_bad_rounds": self.transfer_bad_rounds,
            "bo_transfer_last_mae_delta": self.transfer_last_mae_delta,
            "bo_oof_failed_rounds": self.oof_failed_rounds,
        }


def _require_step_transfer(
    bo_transfer_enabled: bool,
    transfer: BOTransferInfo | None,
) -> BOTransferInfo:
    """Return transfer info for CSV export.

    When BO transfer is enabled, missing transfer info is an error.
    """
    if transfer is not None:
        return transfer
    if bo_transfer_enabled:
        raise ValueError("bo_transfer_enabled is True but transfer info is missing")
    return BOTransferInfo()


def _saturation_step_eads_xyz_name(step: int, energy_adsorption: float) -> str:
    return f"step_{step:03d}_Eads_{energy_adsorption:.4f}.xyz"


def _saturation_step_structure_paths(
    mol_dir: Path,
    step: int,
    energy_adsorption: float,
) -> dict[str, str]:
    """Canonical per-step structure paths for one saturation step.

    For n-tuplet steps (``n_added > 1``) these files hold the shared relaxed
    composite: ``*_best_slab.xyz`` is substrate + all committed units and
    ``*_adsorbate.xyz`` is the concatenated adsorbate pool (see
    ``workflow/joint_tuplet.py`` / ``workflow/composite.py``; per-unit identity
    and per-molecule ``energy_adsorption`` live in the detail-CSV rows).
    """
    return {
        "step_structure_path": str(mol_dir / f"step_{step:03d}_best_slab.xyz"),
        "step_structure_energy_path": str(
            mol_dir / _saturation_step_eads_xyz_name(step, energy_adsorption)
        ),
        "step_adsorbate_path": str(mol_dir / f"step_{step:03d}_adsorbate.xyz"),
    }


def _saturation_detail_row(
    *,
    best: ScreeningResult,
    step: int,
    n_molecules_on_slab: int,
    bo_transfer_enabled: bool,
    transfer_info: BOTransferInfo,
    results_dir: str | Path,
    mol_dir_label: str,
    context_row: Mapping[str, Any] | None,
    include_provenance: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one saturation detail CSV row from a winning placement."""
    mol_dir = saturation_xyz_dir(results_dir, mol_dir_label)
    row = best.to_row(
        context_row=context_row,
        include_provenance=include_provenance,
    ) | {
        "step": step,
        "n_molecules_on_slab": n_molecules_on_slab,
        "bo_transfer_enabled": bo_transfer_enabled,
        **transfer_info.to_saturation_columns(),
        **_saturation_step_structure_paths(mol_dir, step, best.energy_adsorption),
    }
    if extra:
        row.update(dict(extra))
    return row


def _placement_rows_for_results(
    results: Sequence[ScreeningResult],
    *,
    step: int | None,
    step_xyz: Path | None,
    step_vasp: Path | None,
    context_row: Mapping[str, Any] | None,
    include_provenance: bool,
    extra: Mapping[str, Any],
) -> list[dict[str, Any]]:
    tail = ({"step": step} if step is not None else {}) | dict(extra)
    return [
        r.to_row(
            xyz_path=(
                str(step_xyz / conformer_xyz_name(r.placement_id))
                if step_xyz is not None
                else None
            ),
            poscar_path=(
                str(step_vasp / conformer_poscar_relpath(r.placement_id))
                if step_vasp is not None
                and cell_has_volume(r.atoms.get_cell(), positive_only=True)
                else None
            ),
            context_row=context_row,
            include_provenance=include_provenance,
        )
        | tail
        for r in results
    ]


def _committed_step_results(
    best_result: ScreeningResult,
    committed_results: Sequence[ScreeningResult],
    *,
    n_added: int,
) -> list[ScreeningResult]:
    """Placements folded into the coverage slab by one saturation step.

    ``n_added <= 0`` takes precedence: it marks an unbound final step and
    returns ``[]`` (raising :class:`ValueError` if *committed_results* is
    contradictorily non-empty). When ``n_added > 0``, explicit
    *committed_results* win when present; otherwise falls back to
    ``[best_result]`` (preserving positive-``E_ads`` reservoir-bound steps).
    """
    if n_added <= 0:
        if committed_results:
            raise ValueError(
                f"Contradictory saturation step state: n_added={n_added} "
                f"with {len(committed_results)} committed_results"
            )
        return []
    if committed_results:
        return list(committed_results)
    return [best_result]


def _saturation_step_placement_dirs(
    results_dir: str | Path,
    mol_dir_label: str,
    step: int,
    *,
    write_vasp_inputs: bool,
) -> tuple[Path, Path | None]:
    """Return ``(xyz_dir, vasp_dir_or_none)`` for one saturation step."""
    rel = step_placements_dirname(step)
    base = Path(results_dir)
    step_xyz = saturation_xyz_dir(base, mol_dir_label) / rel
    step_vasp = (
        saturation_vasp_dir(base, mol_dir_label) / rel if write_vasp_inputs else None
    )
    return step_xyz, step_vasp


@dataclass
class SaturationStepResult:
    """Result of one step in a sequential saturation run.

    ``n_molecules_on_slab`` records the **pre-step** coverage count (number of
    adsorbates already on the slab before this step); ``n_added`` records how
    many adsorbates this step folded onto the slab.
    """

    step: int
    molecule: str
    n_molecules_on_slab: int
    best_result: ScreeningResult
    all_results: list[ScreeningResult]
    bo_transfer_enabled: bool = False
    transfer: BOTransferInfo | None = None
    # Placements folded this step (1 sequential; >1 n-tuplet; 0 unbound final).
    n_added: int = 1
    # Empty with n_added != 0 → sequential interpretation of best_result
    # (see :func:`_committed_step_results`).
    committed_results: list[ScreeningResult] = field(default_factory=list)

    def committed(self) -> list[ScreeningResult]:
        """Return the placements this step folded into the coverage slab."""
        return _committed_step_results(
            self.best_result, self.committed_results, n_added=self.n_added
        )

    def to_detail_row(
        self,
        *,
        results_dir: str | Path,
        saturation_molecule: str,
        context_row: Mapping[str, Any] | None = None,
        include_provenance: bool = False,
    ) -> dict[str, Any]:
        """Return one saturation detail row for the winning placement.

        Parameters
        ----------
        results_dir
            Base directory used to format structure path strings (no files are
            written).
        saturation_molecule
            Molecule label for the saturation run.
        context_row
            Optional extra context fields to merge into the row.
        include_provenance
            If True, include pre-relax provenance columns.
        """
        info = _require_step_transfer(self.bo_transfer_enabled, self.transfer)
        return _saturation_detail_row(
            best=self.best_result,
            step=self.step,
            n_molecules_on_slab=self.n_molecules_on_slab,
            bo_transfer_enabled=self.bo_transfer_enabled,
            transfer_info=info,
            results_dir=results_dir,
            mol_dir_label=saturation_molecule,
            context_row=context_row,
            include_provenance=include_provenance,
            extra={"molecule": saturation_molecule},
        )

    def to_rows(
        self,
        *,
        results_dir: str | Path,
        saturation_molecule: str,
        context_row: Mapping[str, Any] | None = None,
        write_vasp_inputs: bool = False,
        include_provenance: bool = False,
    ) -> list[dict[str, Any]]:
        """Return detailed rows for every placement evaluated in this step.

        Parameters
        ----------
        results_dir
            Base directory used to format structure path strings (no files are
            written).
        saturation_molecule
            Molecule label for the saturation run.
        context_row
            Optional extra context fields to merge into each row.
        write_vasp_inputs
            If True, include formatted ``poscar_path`` strings for periodic
            placements (no files are written).
        include_provenance
            If True, include pre-relax provenance columns.
        """
        if not self.all_results:
            return []
        step_xyz, step_vasp = _saturation_step_placement_dirs(
            results_dir,
            saturation_molecule,
            self.step,
            write_vasp_inputs=write_vasp_inputs,
        )
        info = _require_step_transfer(
            self.bo_transfer_enabled,
            self.transfer,
        )
        return _placement_rows_for_results(
            self.all_results,
            step=self.step,
            step_xyz=step_xyz,
            step_vasp=step_vasp,
            context_row=context_row,
            include_provenance=include_provenance,
            extra={
                "molecule": saturation_molecule,
                "bo_transfer_enabled": self.bo_transfer_enabled,
                **info.to_saturation_columns(),
            },
        )


@dataclass
class SaturationRunResult:
    """Full saturation run for one molecule: steps until slab is saturated."""

    molecule: str
    steps: list[SaturationStepResult]
    n_molecules_at_saturation: int
    final_slab_atoms: Atoms

    def to_flattened_runs(self) -> list[ScreeningRunResult]:
        """Flatten all saturation steps into screening-like run results."""
        flattened_runs: list[ScreeningRunResult] = []
        for step_result in self.steps:
            step_name = f"{self.molecule}_step_{step_result.step:03d}"
            run = _flatten_step_run(step_name, step_result.all_results)
            if run is not None:
                flattened_runs.append(run)
        return flattened_runs

    def format_completion(
        self,
        *,
        label: str,
        results_dir: str,
        write_vasp_inputs: bool = False,
    ) -> str:
        """Return a canonical multi-line saturation completion summary.

        Parameters
        ----------
        label
            Run label for the summary header.
        results_dir
            Directory where results were saved.
        write_vasp_inputs
            If True, VASP inputs were generated.
        """
        return _format_saturation_completion(
            label=label,
            n_molecules_at_saturation=self.n_molecules_at_saturation,
            n_steps=len(self.steps),
            results_dir=results_dir,
            write_vasp_inputs=write_vasp_inputs,
        )


@dataclass
class BOStepMemory:
    """Transferable BO memory captured from one saturation step."""

    observed_X_rows: list[dict[str, float]] = field(default_factory=list)
    observed_y: list[float] = field(default_factory=list)
    best_energy: float | None = None
    best_X_row: dict[str, float] | None = None
    step_ages: list[int] | None = None
    molecule: str | None = None
    smiles: str | None = None
    label_kind: str = "e_ads"
    observed_is_penalty: list[bool] | None = None


def windowed_bo_step_memories(
    memories: Sequence[BOStepMemory | None],
    *,
    window: int | None,
) -> BOStepMemory | None:
    """Select the most recent *window* step memories and merge them.

    Parameters
    ----------
    memories
        Sequence of BO step memories (may contain None values).
    window
        Number of most recent steps to include, or None to use all.
    """
    if window is None:
        return merge_bo_step_memories(memories)
    if window <= 0:
        return None
    return merge_bo_step_memories(memories[-window:])


def merge_bo_step_memories(
    memories: Sequence[BOStepMemory | None],
) -> BOStepMemory | None:
    """Concatenate observations from multiple prior saturation steps.

    Parameters
    ----------
    memories
        Sequence of BO step memories (may contain None values).
    """
    rows: list[dict[str, float]] = []
    ys: list[float] = []
    ages: list[int] = []
    penalties: list[bool] = []
    has_penalties = False
    best: float | None = None
    best_row: dict[str, float] | None = None
    mol: str | None = None
    smi: str | None = None
    label_kind: str | None = None
    n_total = len(memories)
    for index, mem in enumerate(memories):
        if mem is None:
            continue
        if len(mem.observed_X_rows) != len(mem.observed_y):
            raise ValueError(
                f"BOStepMemory X/y length mismatch at step index {index}: "
                f"{len(mem.observed_X_rows)} vs {len(mem.observed_y)}"
            )
        if not mem.observed_X_rows:
            continue
        if label_kind is None:
            label_kind = mem.label_kind
        elif mem.label_kind != label_kind:
            raise ValueError(
                f"Cannot merge BOStepMemory with mixed label_kind: "
                f"{label_kind!r} vs {mem.label_kind!r} at step index {index}"
            )
        step_age = n_total - 1 - index
        rows.extend(dict(row) for row in mem.observed_X_rows)
        ys.extend(float(v) for v in mem.observed_y)
        n_obs = len(mem.observed_y)
        if mem.observed_is_penalty is not None:
            if len(mem.observed_is_penalty) != n_obs:
                raise ValueError(
                    f"BOStepMemory observed_is_penalty length mismatch at step index "
                    f"{index}: {len(mem.observed_is_penalty)} vs {n_obs}"
                )
            penalties.extend(bool(p) for p in mem.observed_is_penalty)
            has_penalties = True
        else:
            penalties.extend([False] * n_obs)
        if mem.step_ages is not None:
            if len(mem.step_ages) != n_obs:
                raise ValueError(
                    f"BOStepMemory step_ages length mismatch at step index "
                    f"{index}: {len(mem.step_ages)} vs {n_obs}"
                )
            # Already-merged memory: keep its internal ages, shifted by distance.
            ages.extend(int(a) + step_age for a in mem.step_ages)
        else:
            ages.extend([step_age] * n_obs)
        if mem.best_energy is not None:
            mem_best = float(mem.best_energy)
            if math.isfinite(mem_best) and (best is None or mem_best < best):
                best = mem_best
                best_row = dict(mem.best_X_row) if mem.best_X_row is not None else None
        if mem.molecule is not None:
            mol = mem.molecule
        if mem.smiles is not None:
            smi = mem.smiles
    if not rows:
        return None
    return BOStepMemory(
        observed_X_rows=rows,
        observed_y=ys,
        best_energy=best,
        best_X_row=best_row,
        step_ages=ages,
        molecule=mol,
        smiles=smi,
        label_kind=label_kind or "e_ads",
        observed_is_penalty=penalties if has_penalties else None,
    )


@dataclass
class MultiMolSaturationStepResult:
    """Result of one step in a multi-molecule saturation run.

    All molecules compete at each step; the winner (lowest Ω) advances
    the slab state. ``n_molecules_on_slab`` records the **pre-step** coverage
    count before this step's additions (``n_added``). Per-molecule results and
    placement budgets are stored for analysis.
    """

    step: int
    winning_molecule: str
    n_molecules_on_slab: int
    best_result: ScreeningResult
    per_molecule_results: dict[str, list[ScreeningResult]]
    per_molecule_budgets: dict[str, int]
    bo_transfer_enabled: bool = False
    transfer_by_molecule: dict[str, BOTransferInfo | None] = field(default_factory=dict)
    # Placements folded this step (1 sequential; >1 n-tuplet; 0 unbound final).
    n_added: int = 1
    # Empty with n_added != 0 → sequential interpretation of best_result
    # (see :func:`_committed_step_results`).
    committed_results: list[ScreeningResult] = field(default_factory=list)

    def committed(self) -> list[ScreeningResult]:
        """Return the placements this step folded into the coverage slab."""
        return _committed_step_results(
            self.best_result, self.committed_results, n_added=self.n_added
        )

    def to_detail_row(
        self,
        *,
        results_dir: str | Path,
        molecules_label: str,
        context_row: Mapping[str, Any] | None = None,
        include_provenance: bool = False,
    ) -> dict[str, Any]:
        """Return one saturation detail row for the winning placement.

        Parameters
        ----------
        results_dir
            Base directory used to format structure path strings (no files are
            written).
        molecules_label
            Label for the multi-molecule saturation run.
        context_row
            Optional extra context fields to merge into the row.
        include_provenance
            If True, include pre-relax provenance columns.
        """
        transfer = self.transfer_by_molecule.get(self.best_result.molecule)
        if transfer is None:
            transfer = self.transfer_by_molecule.get(self.winning_molecule)
        info = _require_step_transfer(
            self.bo_transfer_enabled,
            transfer,
        )
        return _saturation_detail_row(
            best=self.best_result,
            step=self.step,
            n_molecules_on_slab=self.n_molecules_on_slab,
            bo_transfer_enabled=self.bo_transfer_enabled,
            transfer_info=info,
            results_dir=results_dir,
            mol_dir_label=molecules_label,
            context_row=context_row,
            include_provenance=include_provenance,
            extra={
                "molecules": molecules_label,
                "winning_molecule": self.winning_molecule,
                "per_molecule_budgets": json.dumps(
                    self.per_molecule_budgets, sort_keys=True
                ),
            },
        )

    def to_rows(
        self,
        *,
        results_dir: str | Path,
        molecules_label: str,
        context_row: Mapping[str, Any] | None = None,
        write_vasp_inputs: bool = False,
        include_provenance: bool = False,
    ) -> list[dict[str, Any]]:
        """Return detailed rows for every placement evaluated in this step.

        Parameters
        ----------
        results_dir
            Base directory used to format structure path strings (no files are
            written).
        molecules_label
            Label for the multi-molecule saturation run.
        context_row
            Optional extra context fields to merge into each row.
        write_vasp_inputs
            If True, include formatted ``poscar_path`` strings for periodic
            placements (no files are written).
        include_provenance
            If True, include pre-relax provenance columns.
        """
        base_xyz, base_vasp = _saturation_step_placement_dirs(
            results_dir,
            molecules_label,
            self.step,
            write_vasp_inputs=write_vasp_inputs,
        )
        rows: list[dict[str, Any]] = []
        for pmol, res_list in self.per_molecule_results.items():
            safe_pmol = validate_safe_path_label(pmol, field_name="molecule_name")
            if not res_list:
                continue
            info = _require_step_transfer(
                self.bo_transfer_enabled,
                self.transfer_by_molecule.get(pmol),
            )
            rows.extend(
                _placement_rows_for_results(
                    res_list,
                    step=self.step,
                    step_xyz=base_xyz / safe_pmol,
                    step_vasp=base_vasp / safe_pmol if base_vasp is not None else None,
                    context_row=context_row,
                    include_provenance=include_provenance,
                    extra={
                        "molecules": molecules_label,
                        "winning_molecule": self.winning_molecule,
                        "molecule": pmol,
                        "bo_transfer_enabled": self.bo_transfer_enabled,
                        **info.to_saturation_columns(),
                    },
                )
            )
        return rows


_MAX_SATURATION_LABEL_BYTES: int = 180


def saturation_molecule_label(molecules: Sequence[str]) -> str:
    """Canonical, collision-free directory/CSV label for a multi-molecule saturation run.

    When the escaped joined label exceeds 180 UTF-8 bytes, it is truncated on a
    UTF-8 character boundary and suffixed with ``~h<16hex>`` (SHA-256 of the
    full joined label) so the result stays path-safe and deterministic.
    """
    escaped = [
        str(m).replace("~", "~0").replace("_", "~1")
        for m in sorted(str(x) for x in molecules)
    ]
    joined = "_".join(escaped)
    encoded = joined.encode("utf-8")
    if len(encoded) <= _MAX_SATURATION_LABEL_BYTES:
        return joined
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    suffix = f"~h{digest}"
    max_prefix = _MAX_SATURATION_LABEL_BYTES - len(suffix)
    prefix = encoded[:max_prefix].decode("utf-8", errors="ignore")
    if prefix.endswith("~"):
        prefix = prefix[:-1]
    return f"{prefix}{suffix}"


@dataclass
class MultiMolSaturationRunResult:
    """Full multi-molecule saturation run: molecules compete at each step.

    All molecules in *molecules* are evaluated at every saturation step.
    Sequential competitive steps (``saturation_molecules_per_step == 1``)
    split the placement budget by molecular complexity and advance the
    lowest-``Ω`` single binder. n-tuplet steps fund pure packs before
    mixtures; ``per_molecule_budgets`` are pose-slot counts from those
    shares, and ``winning_molecule`` is ``"+"``-joined in pack order,
    preserving duplicate species (e.g. ``water+water`` or
    ``water+water+hydroxide``).
    """

    molecules: list[str]
    steps: list[MultiMolSaturationStepResult]
    n_molecules_at_saturation: int
    final_slab_atoms: Atoms
    molecule_counts: dict[str, int] = field(default_factory=dict)

    def to_flattened_runs(self) -> list[ScreeningRunResult]:
        """Flatten all saturation steps into per-(step, species) screening runs."""
        label = saturation_molecule_label(self.molecules)
        flattened_runs: list[ScreeningRunResult] = []
        for step_result in self.steps:
            for mol_name, group in step_result.per_molecule_results.items():
                step_name = f"{label}_step_{step_result.step:03d}_{mol_name}"
                run = _flatten_step_run(step_name, list(group))
                if run is not None:
                    flattened_runs.append(run)
        return flattened_runs


def _saturation_run_breakdown_line(
    run: SaturationRunResult | MultiMolSaturationRunResult,
) -> str:
    if isinstance(run, MultiMolSaturationRunResult):
        name = saturation_molecule_label(run.molecules)
        counts = f"; counts={run.molecule_counts}" if run.molecule_counts else ""
        return (
            f"  {name}: {run.n_molecules_at_saturation} molecule(s) at saturation "
            f"({len(run.steps)} step(s)){counts}"
        )
    if isinstance(run, SaturationRunResult):
        return (
            f"  {run.molecule}: {run.n_molecules_at_saturation} molecule(s) at saturation "
            f"({len(run.steps)} step(s))"
        )
    assert_never(run)


@dataclass
class SaturationCampaignResult:
    """High-level result contract for saturation campaign runs."""

    mode: Literal["non_bo", "bo"]
    surface_type: str
    runs: list[SaturationRunResult | MultiMolSaturationRunResult]
    # Per-molecule failure summaries (same shape as BindingCampaignResult).
    failure_summary: dict[str, FailureSummary] = field(default_factory=dict)
    t_ref_s: float = 0.0
    t_total_s: float = 0.0

    def format_failure_summary(self) -> str:
        """Return a canonical human-readable failure summary for all molecules."""
        return _format_failures_by_molecule(self.failure_summary)

    def format_completion(
        self,
        *,
        label: str,
        results_dir: str,
        write_vasp_inputs: bool = False,
    ) -> str:
        """Return a canonical multi-line saturation completion summary.

        Parameters
        ----------
        label
            Run label for the summary header.
        results_dir
            Directory where results were saved.
        write_vasp_inputs
            If True, VASP inputs were generated.
        """
        if not self.runs:
            lines = [f"{label}: no saturation results produced."]
            if self.failure_summary:
                lines.append("")
                lines.append(self.format_failure_summary())
            return "\n".join(lines)

        if len(self.runs) == 1 and isinstance(self.runs[0], SaturationRunResult):
            text = self.runs[0].format_completion(
                label=label,
                results_dir=results_dir,
                write_vasp_inputs=write_vasp_inputs,
            )
            if self.failure_summary:
                text = f"{text}\n\n{self.format_failure_summary()}"
            return text

        total_steps = sum(len(run.steps) for run in self.runs)
        total_mols = sum(run.n_molecules_at_saturation for run in self.runs)
        multi_run = len(self.runs) > 1
        text = _format_saturation_completion(
            label=label,
            n_molecules_at_saturation=total_mols,
            n_steps=total_steps,
            results_dir=results_dir,
            write_vasp_inputs=write_vasp_inputs,
            extra_lines=[_saturation_run_breakdown_line(run) for run in self.runs],
            molecules_at_saturation_label=(
                "Total molecules at saturation (sum across runs)"
                if multi_run
                else "Molecules at saturation"
            ),
            steps_label="Total steps (sum across runs)" if multi_run else "Total steps",
        )
        if self.failure_summary:
            text = f"{text}\n\n{self.format_failure_summary()}"
        return text


@dataclass
class MoleculeCampaignSummary:
    """Compact campaign-facing summary for a molecule."""

    molecule: str
    n_valid_placements: int
    best_adsorption_energy: float | None

    @classmethod
    def from_results(
        cls, molecule: str, results: Sequence[ScreeningResult]
    ) -> MoleculeCampaignSummary:
        """Build a campaign summary from a molecule's screening results."""
        finite_e = [
            float(r.energy_adsorption)
            for r in results
            if math.isfinite(float(r.energy_adsorption))
        ]
        return cls(
            molecule=molecule,
            n_valid_placements=len(finite_e),
            best_adsorption_energy=min(finite_e) if finite_e else None,
        )


@dataclass
class BindingCampaignResult:
    """High-level result contract for campaign runs."""

    mode: Literal["non_bo", "bo"]
    surface_type: str
    run_results: list[ScreeningRunResult]
    molecule_summaries: list[MoleculeCampaignSummary]
    total_configurations: int
    n_molecules: int
    t_ref_s: float
    t_total_s: float
    failure_summary: dict[str, FailureSummary] = field(default_factory=dict)

    def format_results_saved_line(
        self,
        *,
        results_dir: str,
        write_vasp_inputs: bool = False,
    ) -> str:
        """Return a canonical results output line.

        Parameters
        ----------
        results_dir
            Directory where results were saved.
        write_vasp_inputs
            If True, VASP inputs were generated.
        """
        return _format_results_saved_line(
            results_dir=results_dir,
            write_vasp_inputs=write_vasp_inputs,
        )

    def format_summary(
        self,
        *,
        results_dir: str,
        title: str = "Binding energy summary",
        write_vasp_inputs: bool = False,
    ) -> str:
        """Return a canonical multi-line binding summary block.

        Parameters
        ----------
        results_dir
            Directory where results were saved.
        title
            Title for the summary header.
        write_vasp_inputs
            If True, VASP inputs were generated.
        """
        lines = [
            "=" * 60,
            title,
            "=" * 60,
            "(E_ads = E(slab+molecule) - E(slab) - E(molecule); negative = favorable)",
            "",
        ]
        if self.n_molecules == 0 and self.total_configurations == 0:
            lines.append(
                "No molecules processed (all skipped, empty input, or no valid rows)."
            )
            lines.append("")
        summaries = list(self.molecule_summaries)
        if not summaries and self.run_results:
            summaries = [
                MoleculeCampaignSummary.from_results(rr.molecule, rr.results)
                for rr in self.run_results
            ]
        for item in summaries:
            if item.best_adsorption_energy is None:
                lines.append(f"  {item.molecule:12s}: (no unique relaxed structures)")
                continue
            lines.append(
                f"  {item.molecule:12s}: {item.best_adsorption_energy:+.4f} eV  "
                f"({item.n_valid_placements} unique relaxed structures)"
            )
        if self.failure_summary:
            lines.append("")
            lines.append(self.format_failure_summary())
        lines.append("")
        lines.append(
            self.format_results_saved_line(
                results_dir=results_dir,
                write_vasp_inputs=write_vasp_inputs,
            )
        )
        return "\n".join(lines)

    def format_failure_summary(self) -> str:
        """Return a canonical human-readable failure summary for all molecules."""
        return _format_failures_by_molecule(self.failure_summary)
