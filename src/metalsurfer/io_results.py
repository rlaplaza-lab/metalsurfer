"""File I/O: XYZ, VASP inputs, CSV summaries, run metadata."""

import contextlib
import csv
import errno
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Callable, Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, cast

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np
import pandas as pd
from ase import Atoms

from ._csv_coerce import PANDAS_NA_VALUES as _PANDAS_DEFAULT_NA_VALUES
from ._logging import warn_once
from ._utils import cell_has_volume
from .config import AdsorptionConfig
from .ml.schema import config_to_context_row
from .models import (
    MultiMolSaturationRunResult,
    MultiMolSaturationStepResult,
    SaturationRunResult,
    SaturationStepResult,
    ScreeningResult,
    ScreeningRunResult,
    _saturation_step_structure_paths,
    build_molecule_summary,
    saturation_molecule_label,
)
from .result_paths import (
    ADSORPTION_ENERGIES_DETAILED_CSV,
    ADSORPTION_ENERGY_SUMMARY_CSV,
    FINAL_SATURATED_SLAB_XYZ,
    SATURATION_DETAILS_CSV,
    SATURATION_KEY_COLUMNS,
    SATURATION_PLACEMENTS_DETAILED_CSV,
    SATURATION_SUMMARY_CSV,
    conformer_adsorbate_xyz_name,
    conformer_dir_name,
    conformer_xyz_name,
    molecule_adsorbate_only_dir,
    molecule_all_vasp_dir,
    molecule_all_xyz_dir,
    results_dir_for,
    saturation_key_col,
    saturation_vasp_dir,
    saturation_xyz_dir,
    step_placements_dirname,
    validate_safe_path_label,
)

logger = logging.getLogger(__name__)

_STRING_KEY_COLUMNS: frozenset[str] = frozenset(
    {"molecule", "molecules", "winning_molecule", "committed_molecule"}
)
# String metadata/identifier columns whose literal text must not be coerced by
# pandas (e.g. all-digit hex ``context_hash``, ``"none"`` dispersion, ``"4.0"``).
_PRESERVE_STRING_COLUMNS: frozenset[str] = _STRING_KEY_COLUMNS | frozenset(
    {
        "context_hash",
        "schema_version",
        "initial_slab_indices",
        "ctx_dispersion",
        "ctx_model_name",
        "ctx_task_name",
        "ctx_device",
        "ctx_material_type",
    }
)
_NO_DEFAULT_NA_COLUMNS: frozenset[str] = _STRING_KEY_COLUMNS | frozenset(
    {"context_hash", "schema_version", "ctx_dispersion"}
)
_VASP_INCAR_UNSAFE_RE = re.compile(r"[\r\n;#!]+")


class _WrittenAtomsRecord(NamedTuple):
    """Cached artifact paths for an ``Atoms`` instance within one write batch."""

    atoms_ref: Atoms
    xyz_file: Path
    slab_size: int
    adsorbate_xyz_file: Path
    vasp_subdir: Path | None


def _warn_unreadable_existing(path: Path, exc: BaseException) -> None:
    """Warn that an existing results file could not be read and will be replaced."""
    logger.warning("Could not read existing %s (%s); it will be replaced", path, exc)


_UMASK_LOCK = threading.Lock()
_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[Path, list[Any]] = {}
_FLOCK_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    code
    for name in ("ENOSYS", "EOPNOTSUPP", "ENOTSUP", "ENOLCK")
    if isinstance(code := getattr(errno, name, None), int)
)


@contextlib.contextmanager
def _results_dir_lock(results_dir: Path):
    """Serialize read-modify-write metadata/CSV merges and multi-file saturation-step XYZ updates across threads and processes."""
    resolved = Path(results_dir).resolve()
    with _DIR_LOCKS_GUARD:
        entry = _DIR_LOCKS.get(resolved)
        if entry is None:
            entry = [threading.Lock(), 0]
            _DIR_LOCKS[resolved] = entry
        entry[1] += 1
        thread_lock: threading.Lock = entry[0]
    try:
        with thread_lock:
            resolved.mkdir(parents=True, exist_ok=True)
            if fcntl is None:
                yield
                return
            lock_path = resolved / ".metalsurfer.lock"
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                locked = False
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    locked = True
                except OSError as exc:
                    if exc.errno not in _FLOCK_UNSUPPORTED_ERRNOS:
                        raise
                    warn_once(
                        logger,
                        f"flock_unsupported:{exc.errno}",
                        "File locking (flock) unsupported for %s (%s); "
                        "continuing with in-process locking only",
                        lock_path,
                        exc,
                    )
                try:
                    yield
                finally:
                    if locked:
                        try:
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                        except OSError as exc:
                            if exc.errno not in _FLOCK_UNSUPPORTED_ERRNOS:
                                raise
    finally:
        with _DIR_LOCKS_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                _DIR_LOCKS.pop(resolved, None)


def _read_proc_self_umask() -> int | None:
    """Read current process umask from ``/proc/self/status`` without mutating it."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        return None
    return None


def _default_new_file_mode() -> int:
    """Return ``0o666 & ~umask`` without leaving a modified process umask."""
    cur = _read_proc_self_umask()
    if cur is None:
        with _UMASK_LOCK:
            cur = os.umask(0o022)
            os.umask(cur)
    return 0o666 & ~cur


def _fsync_path(target: Path, *, is_dir: bool = False) -> None:
    """Flush OS file or directory metadata to disk; ignore unsupported filesystems."""
    flags = os.O_RDONLY
    if is_dir and hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(target, flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_replace_write(
    path: Path, write_fn: Callable[[Path], Any], *, fsync: bool = True
) -> None:
    """Write via a same-directory temp file, optional fsync, then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp = Path(tf.name)
    try:
        write_fn(tmp)
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except FileNotFoundError:
            mode = _default_new_file_mode()
        os.chmod(tmp, mode)
        if fsync:
            _fsync_path(tmp)
        os.replace(tmp, path)
        if fsync:
            _fsync_path(path.parent, is_dir=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, content: str, *, fsync: bool = True) -> None:
    """Atomically write UTF-8 text to *path*."""
    _atomic_replace_write(
        path, lambda tmp: tmp.write_text(content, encoding="utf-8"), fsync=fsync
    )


def _json_default(obj: Any) -> Any:
    return obj.item() if isinstance(obj, np.generic) else str(obj)


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write *payload* as indented UTF-8 JSON."""

    def _write(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=_json_default)

    _atomic_replace_write(path, _write)


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write *df* as a UTF-8 CSV."""

    def _write(tmp: Path) -> None:
        df.to_csv(tmp, index=False, encoding="utf-8")

    _atomic_replace_write(path, _write)


def _read_csv_or_none(path: Path) -> pd.DataFrame | None:
    """Read a CSV, or ``None`` if missing. Raises ``OSError`` if unreadable."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            header_cols = next((row for row in csv.reader(f) if row), None)
        if header_cols is None:
            _warn_unreadable_existing(
                path, pd.errors.EmptyDataError("No columns to parse from file")
            )
            return None
        na_map: dict[Any, list[str]] = {
            col: (
                [""]
                if col in _NO_DEFAULT_NA_COLUMNS
                else list(_PANDAS_DEFAULT_NA_VALUES)
            )
            for col in header_cols
        }
        dtype_map: dict[Any, Any] = {
            col: object for col in header_cols if col in _PRESERVE_STRING_COLUMNS
        }
        return pd.read_csv(
            path,
            keep_default_na=False,
            na_values=na_map,
            dtype=dtype_map,
        )
    except pd.errors.EmptyDataError as exc:
        _warn_unreadable_existing(path, exc)
        return None
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, csv.Error) as exc:
        raise OSError(f"Existing results CSV is unreadable ({path}): {exc}") from exc


def _link_or_copy_replace(src: Path | str, dst: Path | str) -> None:
    """Hard-link (or copy) *src* onto *dst* without a visibility gap.

    Links/copies into a same-directory temp name, then ``os.replace``s onto
    *dst* so readers never observe a missing energy-tagged path mid-write.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    if src_p.exists() and dst_p.exists() and os.path.samefile(src_p, dst_p):
        return
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=dst_p.parent,
        prefix=f".{dst_p.name}.",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp = Path(tf.name)
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(src_p, tmp)
        except OSError as exc:
            if exc.errno in (
                errno.EXDEV,
                errno.EPERM,
                errno.EACCES,
                errno.EMLINK,
                errno.EINVAL,
                errno.EOPNOTSUPP,
                getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
            ):
                shutil.copyfile(src_p, tmp)
            else:
                raise
        os.replace(tmp, dst_p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _build_run_metadata(
    *,
    surface_type: str,
    config: AdsorptionConfig,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical run metadata payload."""
    metadata: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "surface_type": surface_type,
        "config": config.to_dict(),
        "placement_filter_set": config.placement_filter is not None,
    }
    if extra_fields:
        metadata.update(extra_fields)
    return metadata


_ATOMIC_REPLACE_METADATA_KEYS: frozenset[str] = frozenset(
    {"config", "resolved_configs"}
)


def _merge_run_metadata(
    existing: dict[str, Any] | None,
    updates: dict[str, Any],
    *,
    merge_resolved_configs: bool = False,
) -> dict[str, Any]:
    """Merge *updates* into *existing* run metadata (replacing atomic keys wholesale).

    When *merge_resolved_configs* is ``True`` and *updates* supplies a non-empty
    ``resolved_configs`` mapping alongside an existing ``resolved_configs``
    mapping, top-level molecule keys are shallow-merged
    (``{**existing_rc, **new_rc}``) so untouched molecules are preserved while
    each updated molecule's config is still replaced wholesale.
    """
    merged = {} if existing is None else dict(existing)
    for key, value in updates.items():
        if key in _ATOMIC_REPLACE_METADATA_KEYS:
            if value is None:
                merged.pop(key, None)
            elif (
                key == "resolved_configs"
                and merge_resolved_configs
                and isinstance(value, dict)
                and value
                and isinstance(merged.get(key), dict)
            ):
                merged[key] = {**cast(dict[str, Any], merged[key]), **value}
            else:
                merged[key] = value
        elif (
            key in merged and isinstance(merged[key], dict) and isinstance(value, dict)
        ):
            merged[key] = _merge_run_metadata(
                cast(dict[str, Any], merged[key]),
                cast(dict[str, Any], value),
            )
        else:
            merged[key] = value
    return merged


def _write_run_metadata_file(
    results_dir: Path,
    metadata: dict[str, Any],
    *,
    merge_resolved_configs: bool = False,
) -> Path:
    """Write run metadata JSON under *results_dir*, merging with any existing file."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "run_metadata.json"
    with _results_dir_lock(results_dir):
        existing: dict[str, Any] | None = None
        if path.is_file():
            try:
                with path.open(encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing = loaded
                else:
                    _warn_unreadable_existing(
                        path,
                        ValueError(
                            f"Expected JSON object, got {type(loaded).__name__}"
                        ),
                    )
                    existing = None
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                _warn_unreadable_existing(path, exc)
                existing = None
        merged = _merge_run_metadata(
            existing, metadata, merge_resolved_configs=merge_resolved_configs
        )
        _atomic_write_json(path, merged)
    return path


def write_run_settings(
    surface_type: str,
    config: AdsorptionConfig,
    *,
    merge_resolved_configs: bool = False,
    **run_info: Any,
) -> None:
    """Persist run config and optional run info to ``run_metadata.json``.

    Standard top-level keys written to ``run_metadata.json`` are:

    - ``timestamp``: UTC ISO-8601 timestamp of the write.
    - ``surface_type``: Campaign surface type label.
    - ``config``: As-authored JSON-safe :class:`~metalsurfer.AdsorptionConfig`
      mapping (callables such as ``placement_filter`` omitted).
    - ``placement_filter_set``: Whether ``config.placement_filter`` was set.
    - Optional campaign/timing fields passed via ``**run_info``, such as
      ``campaign``, ``campaign_kind``, ``mode``, ``molecules``,
      ``n_molecules``, ``resolved_configs`` (per-run/molecule autotuned
      saturation configs), ``input``, ``results``, and ``timing``.

    Existing metadata in the results directory is merged under a directory lock:
    nested dict blocks (such as ``input``, ``results``, and ``timing``) are
    merged recursively, whereas ``config`` and ``resolved_configs`` use
    atomic-replace/delete semantics — a non-``None`` value replaces the block
    wholesale and ``None`` deletes the key. When *merge_resolved_configs* is
    ``True`` and a non-empty ``resolved_configs`` dict is supplied alongside an
    existing dict, top-level molecule keys are shallow-merged
    (``{**existing, **new}``) so resumed subset runs preserve prior molecules
    while replacing updated molecules' configs wholesale.

    Parameters
    ----------
    surface_type
        Campaign surface type label.
    config
        Adsorption configuration.
    merge_resolved_configs
        When ``True``, shallow-merge a non-empty ``resolved_configs`` dict into
        existing ``resolved_configs`` instead of replacing it wholesale.
    **run_info
        Optional additional run metadata fields.
    """
    results_dir = results_dir_for(surface_type)
    metadata = _build_run_metadata(
        surface_type=surface_type,
        config=config,
        extra_fields=run_info,
    )
    path = _write_run_metadata_file(
        results_dir, metadata, merge_resolved_configs=merge_resolved_configs
    )
    logger.info("Run settings written to %s", path)


def setup_directories(
    surface_types: list[str],
    *,
    write_vasp_inputs: bool = False,
) -> None:
    """Create the results directory tree for each surface type.

    Parameters
    ----------
    surface_types
        List of surface type labels.
    write_vasp_inputs
        Whether to also create the ``vasp_inputs`` subdirectory.
    """
    for st in surface_types:
        results_dir = results_dir_for(st)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "xyz_structures").mkdir(parents=True, exist_ok=True)
        if write_vasp_inputs:
            (results_dir / "vasp_inputs").mkdir(parents=True, exist_ok=True)


def _write_placement_artifacts(
    entry: ScreeningResult,
    *,
    xyz_dir: Path | str,
    adsorbate_xyz_dir: Path | str,
    vasp_parent: Path | str | None,
    molecule_name: str,
    system_name: str | None,
    config: AdsorptionConfig,
    log_save: bool = True,
    seen_atoms: dict[int, _WrittenAtomsRecord] | None = None,
) -> None:
    """Write full-slab XYZ, adsorbate-only XYZ, and VASP inputs for one placement."""
    pid = entry.placement_id
    xyz_base = Path(xyz_dir)
    ads_base = Path(adsorbate_xyz_dir)
    xyz_file = xyz_base / conformer_xyz_name(pid)
    adsorbate_xyz_file = ads_base / conformer_adsorbate_xyz_name(pid)
    vasp_subdir = (
        Path(vasp_parent) / conformer_dir_name(pid)
        if config.write_vasp_inputs and vasp_parent is not None
        else None
    )

    atoms_id = id(entry.atoms)
    prior = seen_atoms.get(atoms_id) if seen_atoms is not None else None
    if prior is not None and prior.atoms_ref is entry.atoms:
        if prior.xyz_file != xyz_file:
            _link_or_copy_replace(prior.xyz_file, xyz_file)
        if prior.slab_size == entry.slab_size:
            if prior.adsorbate_xyz_file != adsorbate_xyz_file:
                _link_or_copy_replace(prior.adsorbate_xyz_file, adsorbate_xyz_file)
        else:
            adsorbate_atoms = entry.atoms[entry.slab_size :]
            _write_clean_xyz(adsorbate_atoms, str(adsorbate_xyz_file))
        if vasp_subdir is not None and prior.vasp_subdir != vasp_subdir:
            _write_vasp_inputs(
                entry.atoms,
                str(vasp_subdir),
                molecule_name,
                system_name=system_name,
                config=config,
            )
    else:
        _write_clean_xyz(entry.atoms, str(xyz_file))
        adsorbate_atoms = entry.atoms[entry.slab_size :]
        _write_clean_xyz(adsorbate_atoms, str(adsorbate_xyz_file))
        if vasp_subdir is not None:
            _write_vasp_inputs(
                entry.atoms,
                str(vasp_subdir),
                molecule_name,
                system_name=system_name,
                config=config,
            )
        if seen_atoms is not None:
            seen_atoms[atoms_id] = _WrittenAtomsRecord(
                atoms_ref=entry.atoms,
                xyz_file=xyz_file,
                slab_size=entry.slab_size,
                adsorbate_xyz_file=adsorbate_xyz_file,
                vasp_subdir=vasp_subdir,
            )

    if log_save:
        logger.info(
            "Saved placement %d: E_ads = %.4f eV -> %s (adsorbate: %s)",
            pid,
            entry.energy_adsorption,
            xyz_file,
            adsorbate_xyz_file,
        )


def _write_placement_batch_artifacts(
    results: Sequence[ScreeningResult],
    *,
    xyz_dir: Path,
    adsorbate_xyz_dir: Path,
    vasp_parent: Path | None,
    molecule_name: str,
    system_name: str | None,
    config: AdsorptionConfig,
    log_save: bool,
) -> None:
    """Write XYZ/VASP artifacts for a batch of results, deduplicating shared atoms."""
    seen_atoms: dict[int, _WrittenAtomsRecord] = {}
    for entry in results:
        _write_placement_artifacts(
            entry,
            xyz_dir=xyz_dir,
            adsorbate_xyz_dir=adsorbate_xyz_dir,
            vasp_parent=vasp_parent,
            molecule_name=molecule_name,
            system_name=system_name,
            config=config,
            log_save=log_save,
            seen_atoms=seen_atoms,
        )


def _merge_and_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    key_col: str | None = "molecule",
    prune_keys: Collection[str] | None = None,
    prune_key_col: str | None = None,
) -> None:
    """Merge *rows* into *path* (preserving untouched keys), optionally pruning stale keys."""
    prune_set = {str(k) for k in prune_keys} if prune_keys else set()
    if not rows and (not prune_set or not path.exists()):
        return
    with _results_dir_lock(path.parent):
        if rows:
            new_df = pd.DataFrame(rows)
            resolved_key_col = (
                key_col if key_col is not None else saturation_key_col(new_df.columns)
            )
            merged = _merge_preserving_existing_molecules(
                path, new_df, key_col=resolved_key_col
            )
            if prune_set and (
                prune_key_col is None or resolved_key_col == prune_key_col
            ):
                present = (
                    {
                        str(v)
                        for v in new_df[resolved_key_col].dropna().tolist()
                        if str(v) != ""
                    }
                    if resolved_key_col in new_df.columns
                    else set()
                )
                effective_prune = prune_set - present
            else:
                effective_prune = set()
        else:
            existing = _read_csv_or_none(path)
            if existing is None or existing.empty:
                return
            merged = existing
            resolved_key_col = prune_key_col or key_col or "molecule"
            effective_prune = prune_set

        if effective_prune:
            if resolved_key_col in merged.columns:
                drop = _matching_csv_key_mask(
                    merged, effective_prune, key_col=resolved_key_col
                )
                if rows or bool(drop.any()):
                    _atomic_to_csv(merged[~drop], path)
                return
            logger.warning(
                "Cannot prune stale rows for %s from %s: expected key column %r "
                "is absent (found columns: %s)",
                sorted(effective_prune),
                path,
                resolved_key_col,
                sorted(str(c) for c in merged.columns),
            )
        if rows:
            _atomic_to_csv(merged, path)


def save_molecule_results(
    molecule_name: str,
    results: list[ScreeningResult],
    surface_type: str = "manual",
    system_name: str | None = None,
    *,
    config: AdsorptionConfig,
) -> None:
    """Write XYZ and VASP input files for each result.

    Parameters
    ----------
    molecule_name
        Name of the molecule.
    results
        Screening results to save.
    surface_type
        Campaign surface type label.
    system_name
        Optional system identifier for VASP inputs.
    config
        Adsorption configuration.
    """
    if not results:
        return
    results_dir = results_dir_for(surface_type)
    xyz_dir = molecule_all_xyz_dir(results_dir, molecule_name)
    mol_xyz_dir = molecule_adsorbate_only_dir(results_dir, molecule_name)
    vasp_dir = molecule_all_vasp_dir(results_dir, molecule_name)
    xyz_dir.mkdir(parents=True, exist_ok=True)
    mol_xyz_dir.mkdir(parents=True, exist_ok=True)
    if config.write_vasp_inputs:
        vasp_dir.mkdir(parents=True, exist_ok=True)
    _write_placement_batch_artifacts(
        results,
        xyz_dir=xyz_dir,
        adsorbate_xyz_dir=mol_xyz_dir,
        vasp_parent=vasp_dir,
        molecule_name=molecule_name,
        system_name=system_name,
        config=config,
        log_save=True,
    )


def screening_run_result(
    molecule_name: str,
    results: list[ScreeningResult],
) -> ScreeningRunResult:
    """Build a :class:`ScreeningRunResult` for :func:`save_summary_results` after a campaign.

    Parameters
    ----------
    molecule_name
        Name of the molecule.
    results
        Screening results to include in the run result.
    """
    summary = build_molecule_summary(molecule_name, results)
    return ScreeningRunResult(
        molecule=molecule_name,
        results=results,
        summary=summary,
    )


def save_single_molecule_results(
    molecule_name: str,
    results: list[ScreeningResult],
    surface_type: str = "manual",
    system_name: str | None = None,
    *,
    config: AdsorptionConfig,
    material_type: str,
    write_csv: bool = True,
) -> None:
    """Write XYZ, POSCAR, and CSV for a single molecule's screening results.

    Convenience helper for single-molecule runs (e.g. process_molecule).
    Saves structures and builds a detailed + summary CSV.

    For multi-molecule campaigns, pass ``write_csv=False`` in the loop (structures only),
    accumulate :class:`ScreeningRunResult` via :func:`screening_run_result`, then call
    :func:`save_summary_results` and :func:`write_run_settings` once at the end.

    Parameters
    ----------
    molecule_name
        Name of the molecule.
    results
        Screening results to save.
    surface_type
        Campaign surface type label.
    system_name
        Optional system identifier for VASP inputs.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    write_csv
        Whether to write the detailed and summary CSV files.
    """
    if not results:
        logger.warning("No results to save for %s", molecule_name)
        return
    save_molecule_results(
        molecule_name,
        results,
        surface_type=surface_type,
        system_name=system_name,
        config=config,
    )
    if not write_csv:
        return
    run_result = screening_run_result(molecule_name, results)
    save_summary_results(
        [run_result],
        surface_type=surface_type,
        config=config,
        material_type=material_type,
    )
    write_run_settings(
        surface_type,
        config,
        molecule=molecule_name,
        n_configurations=len(results),
    )


def _concat_union_frames(*frames: pd.DataFrame) -> pd.DataFrame:
    """Column-union concat that avoids pandas' all-NA ``FutureWarning``.

    Pandas warns when concatenating frames that contain all-NA columns. Drop
    those columns before concat, then reindex to the full column union so the
    schema (including currently empty optional fields) is preserved.
    """
    if not frames:
        return pd.DataFrame()
    columns: list[Any] = []
    seen: set[Any] = set()
    for frame in frames:
        if frame.columns.has_duplicates:
            dups = sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})
            raise ValueError(
                f"Cannot concatenate DataFrame with duplicate column labels: {dups}"
            )
        for col in frame.columns:
            if col not in seen:
                seen.add(col)
                columns.append(col)

    nonempty = [frame for frame in frames if not frame.empty]
    if len(nonempty) <= 1:
        return (nonempty[0] if nonempty else frames[0]).reindex(columns=columns)

    stripped = [
        frame.loc[:, [c for c in frame.columns if not frame[c].isna().all()]]
        for frame in nonempty
    ]
    return pd.concat(stripped, ignore_index=True).reindex(columns=columns)


def _matching_csv_key_mask(
    df: pd.DataFrame, keys: set[str], *, key_col: str
) -> pd.Series:
    """Return boolean mask of rows in *df* matching *keys* on *key_col*."""
    existing_keys = df[key_col].fillna("").astype(str)
    mask = existing_keys.isin(keys)
    if key_col == "molecule" and "molecules" in df.columns:
        mask = mask & (df["molecules"].isna() | (df["molecules"] == ""))
    return mask


def _merge_preserving_existing_molecules(
    path: Path, new_df: pd.DataFrame, *, key_col: str = "molecule"
) -> pd.DataFrame:
    """Merge *new_df* into an existing CSV, preserving untouched molecules.

    Incremental runs (``skip_existing=True``) hand us only the molecules
    processed in *this* run, so a plain truncating write would delete the rows
    for every molecule that was skipped -- and those rows are exactly what
    ``skip_existing`` reads back to decide what to skip. Rows for molecules
    present in *new_df* are replaced (they were just recomputed); rows for any
    other molecule are carried over. Columns are unioned so a schema change
    between runs widens the file instead of misaligning it.
    """
    existing = _read_csv_or_none(path)
    if existing is None:
        return new_df
    if new_df.empty:
        return existing
    if key_col not in new_df.columns:
        return new_df
    if key_col not in existing.columns:
        other_keys = [c for c in SATURATION_KEY_COLUMNS if c != key_col]
        if any(other in existing.columns for other in other_keys):
            return _concat_union_frames(existing, new_df)
        logger.warning(
            "Existing %s has no %r column; dropping %d prior row(s) and writing new results only",
            path,
            key_col,
            len(existing),
        )
        return new_df
    new_keys = {str(v) for v in new_df[key_col].dropna().tolist() if str(v) != ""}
    retained = existing[~_matching_csv_key_mask(existing, new_keys, key_col=key_col)]
    if retained.empty:
        return new_df
    logger.info(
        "Merging %d new row(s) into %s, preserving %d row(s) from previous runs",
        len(new_df),
        path,
        len(retained),
    )
    return _concat_union_frames(retained, new_df)


def save_summary_results(
    run_results: list[ScreeningRunResult],
    surface_type: str = "manual",
    *,
    config: AdsorptionConfig,
    material_type: str,
    include_structure_paths: bool = True,
) -> None:
    """Write detailed and summary CSV files from typed run results.

    When config is provided, each detailed row is extended with computation
    context. Lean default writes ``context_hash`` / ``schema_version`` only;
    set ``export_placement_provenance=True`` for full ``ctx_*`` settings and
    ``initial_*`` placement provenance.

    Existing rows for molecules that are not part of *run_results* are
    preserved, so incremental runs do not discard earlier results.

    Parameters
    ----------
    run_results
        List of screening run results to export.
    surface_type
        Campaign surface type label.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    include_structure_paths
        Include ``xyz_path`` (and ``poscar_path`` when ``config.write_vasp_inputs``
        is enabled) columns pointing to exported structure files.
    """
    results_dir = results_dir_for(surface_type)
    include_provenance = bool(config.export_placement_provenance)
    context_row = config_to_context_row(
        config,
        material_type=material_type,
        include_provenance=include_provenance,
    )
    write_vasp = config.write_vasp_inputs
    all_rows: list[dict[str, Any]] = []
    for rr in run_results:
        all_rows.extend(
            rr.to_rows(
                results_dir=results_dir if include_structure_paths else None,
                context_row=context_row,
                write_vasp_inputs=write_vasp,
                include_provenance=include_provenance,
            )
        )
    if not all_rows:
        logger.warning("No results to save")
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    _merge_and_write_csv(results_dir / ADSORPTION_ENERGIES_DETAILED_CSV, all_rows)

    summary_rows = [
        row
        for rr in run_results
        if (row := rr.to_summary_row(context_row=context_row)) is not None
    ]
    if summary_rows:
        _merge_and_write_csv(results_dir / ADSORPTION_ENERGY_SUMMARY_CSV, summary_rows)

    logger.info("Saved summary results to %s", results_dir)


def _write_saturation_csv_bundle(
    results_dir: str | Path,
    *,
    detail_rows: list[dict[str, Any]],
    placement_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    save_all: bool,
) -> None:
    """Write the saturation CSV bundle, preserving untouched molecules.

    When a rerun produces zero steps for a molecule, any stale detail or
    placement rows for that molecule are pruned from existing CSVs.
    """
    results_root = Path(results_dir)
    replaced_key_col = saturation_key_col({key for row in summary_rows for key in row})
    replaced_keys = {
        str(row[replaced_key_col])
        for row in summary_rows
        if row.get(replaced_key_col) not in (None, "")
    }

    _merge_and_write_csv(
        results_root / SATURATION_DETAILS_CSV,
        detail_rows,
        key_col=None,
        prune_keys=replaced_keys,
        prune_key_col=replaced_key_col,
    )
    _merge_and_write_csv(
        results_root / SATURATION_PLACEMENTS_DETAILED_CSV,
        placement_rows if save_all else [],
        key_col=None,
        prune_keys=replaced_keys,
        prune_key_col=replaced_key_col,
    )
    if summary_rows:
        _merge_and_write_csv(
            results_root / SATURATION_SUMMARY_CSV,
            summary_rows,
            key_col=None,
        )


def _write_saturation_step_bundle(
    best: ScreeningResult,
    *,
    mol_dir: Path,
    step: int,
    vasp_mol_dir: Path | None,
    molecule_name: str,
    config: AdsorptionConfig,
    system_name: str | None = None,
) -> None:
    _write_saturation_step_xyz(best, mol_dir, step)
    if vasp_mol_dir is not None:
        _write_vasp_inputs(
            best.atoms,
            vasp_mol_dir / f"step_{step:03d}",
            molecule_name,
            system_name=system_name,
            config=config,
        )


def _write_saturation_placement_tree(
    results: Sequence[ScreeningResult],
    *,
    step_xyz: Path,
    step_vasp: Path | None,
    molecule_name: str,
    config: AdsorptionConfig,
    system_name: str | None = None,
) -> None:
    if not results:
        return
    _write_placement_batch_artifacts(
        results,
        xyz_dir=step_xyz,
        adsorbate_xyz_dir=step_xyz,
        vasp_parent=step_vasp,
        molecule_name=molecule_name,
        system_name=system_name,
        config=config,
        log_save=False,
    )


def _write_saturation_run_structures(
    *,
    mol_dir: Path,
    vasp_mol_dir: Path | None,
    steps: Sequence[SaturationStepResult | MultiMolSaturationStepResult],
    config: AdsorptionConfig,
    save_all: bool,
    molecule_name_for_step,
    system_name: str | None = None,
) -> None:
    """Write per-step best slabs and optional placement trees for a saturation run."""
    for step_result in steps:
        step = step_result.step
        _write_saturation_step_bundle(
            step_result.best_result,
            mol_dir=mol_dir,
            step=step,
            vasp_mol_dir=vasp_mol_dir,
            molecule_name=molecule_name_for_step(step_result),
            config=config,
            system_name=system_name,
        )
        if not save_all:
            continue
        rel = step_placements_dirname(step)
        if isinstance(step_result, MultiMolSaturationStepResult):
            for pmol, res_list in step_result.per_molecule_results.items():
                safe_pmol = validate_safe_path_label(pmol, field_name="molecule_name")
                _write_saturation_placement_tree(
                    res_list,
                    step_xyz=mol_dir / rel / safe_pmol,
                    step_vasp=(
                        vasp_mol_dir / rel / safe_pmol
                        if vasp_mol_dir is not None
                        else None
                    ),
                    molecule_name=safe_pmol,
                    config=config,
                    system_name=system_name,
                )
        else:
            _write_saturation_placement_tree(
                step_result.all_results,
                step_xyz=mol_dir / rel,
                step_vasp=(vasp_mol_dir / rel if vasp_mol_dir is not None else None),
                molecule_name=step_result.molecule,
                config=config,
                system_name=system_name,
            )


def _persist_saturation_outputs(
    *,
    config: AdsorptionConfig,
    results_dir: Path,
    detail_rows: list[dict[str, Any]],
    placement_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    structure_runs: Sequence[
        tuple[
            str,
            Sequence[SaturationStepResult | MultiMolSaturationStepResult],
            Atoms | None,
            Any,
        ]
    ],
    log_message: str,
    system_name: str | None = None,
) -> None:
    """Shared writer for single- and multi-molecule saturation artifacts.

    Writes detail/placement/summary CSVs and per-run step trees + final slabs.
    Callers only specialize label columns when building rows.
    """
    save_all = config.saturation_save_all_placements
    _write_saturation_csv_bundle(
        results_dir,
        detail_rows=detail_rows,
        placement_rows=placement_rows,
        summary_rows=summary_rows,
        save_all=save_all,
    )
    for dir_label, steps, final_slab_atoms, molecule_name_for_step in structure_runs:
        mol_dir = saturation_xyz_dir(results_dir, dir_label)
        vasp_mol_dir = (
            saturation_vasp_dir(results_dir, dir_label)
            if config.write_vasp_inputs
            else None
        )
        _write_saturation_run_structures(
            mol_dir=mol_dir,
            vasp_mol_dir=vasp_mol_dir,
            steps=steps,
            config=config,
            save_all=save_all,
            molecule_name_for_step=molecule_name_for_step,
            system_name=system_name,
        )
        if final_slab_atoms is not None:
            _write_clean_xyz(final_slab_atoms, mol_dir / FINAL_SATURATED_SLAB_XYZ)
    logger.info(log_message, results_dir.as_posix())


def _collect_saturation_csv_rows(
    steps: Sequence[SaturationStepResult | MultiMolSaturationStepResult],
    *,
    results_dir: str | Path,
    context_row: dict[str, Any],
    include_provenance: bool,
    save_all: bool,
    write_vasp: bool,
    step_kwargs: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    detail_rows: list[dict[str, Any]] = []
    placement_rows: list[dict[str, Any]] = []
    for step_result in steps:
        base_detail_row = step_result.to_detail_row(
            results_dir=results_dir,
            context_row=context_row,
            include_provenance=include_provenance,
            **step_kwargs,
        )
        committed_units = step_result.committed()
        if not committed_units:
            detail_rows.append(base_detail_row)
        else:
            # Populate every detail row (including index 0) from its committed
            # unit; ``committed_molecule`` is emitted only on n-tuplet steps.
            is_tuplet = len(committed_units) > 1
            is_multi_mol = isinstance(step_result, MultiMolSaturationStepResult)
            for winner in committed_units:
                winner_row = dict(base_detail_row)
                if winner is not step_result.best_result:
                    unit_fields = winner.to_row(include_provenance=include_provenance)
                    if not is_multi_mol:
                        unit_fields.pop("molecule", None)
                    winner_row.update(unit_fields)
                if is_tuplet:
                    winner_row["committed_molecule"] = winner.molecule
                detail_rows.append(winner_row)
        if not save_all:
            continue
        placement_rows.extend(
            step_result.to_rows(
                results_dir=results_dir,
                context_row=context_row,
                write_vasp_inputs=write_vasp,
                include_provenance=include_provenance,
                **step_kwargs,
            )
        )
    return detail_rows, placement_rows


def _persist_saturation_run(
    *,
    surface_type: str,
    config: AdsorptionConfig,
    material_type: str,
    batches: Sequence[
        tuple[
            Sequence[SaturationStepResult | MultiMolSaturationStepResult],
            dict[str, Any],
        ]
    ],
    summary_rows_factory: Callable[[str], list[dict[str, Any]]],
    structure_runs: Sequence[
        tuple[
            str,
            Sequence[SaturationStepResult | MultiMolSaturationStepResult],
            Atoms | None,
            Any,
        ]
    ],
    log_message: str,
    system_name: str | None = None,
) -> None:
    """Shared persistence path for single- and multi-molecule saturation runs.

    Summary rows and structure trees are supplied by the caller; the summary CSV
    keeps the run-specific label column (``molecule`` vs ``molecules``).
    """
    write_vasp = config.write_vasp_inputs
    results_dir_path = results_dir_for(surface_type)
    results_dir_path.mkdir(parents=True, exist_ok=True)
    results_dir = results_dir_path.as_posix()
    include_provenance = bool(config.export_placement_provenance)
    context_row = config_to_context_row(
        config,
        material_type=material_type,
        include_provenance=include_provenance,
    )
    context_meta = {
        key: context_row[key]
        for key in ("schema_version", "context_hash")
        if key in context_row
    }
    detail_rows: list[dict[str, Any]] = []
    placement_rows: list[dict[str, Any]] = []
    save_all = config.saturation_save_all_placements
    for steps, step_kwargs in batches:
        d_rows, p_rows = _collect_saturation_csv_rows(
            steps,
            results_dir=results_dir,
            context_row=context_row,
            include_provenance=include_provenance,
            save_all=save_all,
            write_vasp=write_vasp,
            step_kwargs=step_kwargs,
        )
        detail_rows.extend(d_rows)
        placement_rows.extend(p_rows)
    summary_rows = [
        {**row, **context_meta} for row in summary_rows_factory(results_dir)
    ]
    _persist_saturation_outputs(
        config=config,
        results_dir=results_dir_path,
        detail_rows=detail_rows,
        placement_rows=placement_rows,
        summary_rows=summary_rows,
        structure_runs=structure_runs,
        log_message=log_message,
        system_name=system_name,
    )


def save_saturation_results(
    saturation_results: Sequence[SaturationRunResult | MultiMolSaturationRunResult],
    surface_type: str = "manual",
    *,
    config: AdsorptionConfig,
    material_type: str,
    write_settings: bool = True,
    system_name: str | None = None,
) -> None:
    """Write saturation CSV summaries and per-step structures.

    Single-molecule and multi-molecule entries are partitioned and all of them
    are persisted. Unrecognized types are skipped with a warning.

    If ``config.saturation_save_all_placements`` is true (default), also writes
    ``SATURATION_PLACEMENTS_DETAILED_CSV`` and, for each step, every structure in
    ``all_results`` under ``step_{NNN}_placements/`` (mirroring screening
    ``conformer_*`` layout). The per-step best-slab files are always written.

    Parameters
    ----------
    saturation_results
        Sequence of saturation run results.
    surface_type
        Campaign surface type label.
    config
        Adsorption configuration.
    material_type
        ``"slab"``, ``"nanoparticle"``, or ``"porous"``.
    write_settings
        Whether to also emit ``run_metadata.json`` alongside the CSV exports.
    system_name
        Optional system identifier written into VASP INCAR headers.
    """
    if not saturation_results:
        logger.warning("No saturation results to save")
        return

    singles: list[SaturationRunResult] = []
    multis: list[MultiMolSaturationRunResult] = []
    n_unknown = 0
    for item in saturation_results:
        if isinstance(item, MultiMolSaturationRunResult):
            multis.append(item)
        elif isinstance(item, SaturationRunResult):
            singles.append(item)
        else:
            n_unknown += 1
    if n_unknown:
        logger.warning("Skipping %d unrecognized saturation result(s)", n_unknown)

    if not singles and not multis:
        return

    if multis:
        labeled = [(saturation_molecule_label(r.molecules), r) for r in multis]
        _persist_saturation_run(
            surface_type=surface_type,
            config=config,
            material_type=material_type,
            batches=[
                (r.steps, {"molecules_label": mol_label}) for mol_label, r in labeled
            ],
            summary_rows_factory=lambda results_dir: [
                {
                    "molecules": mol_label,
                    "n_molecules_at_saturation": r.n_molecules_at_saturation,
                    "n_steps": len(r.steps),
                    "molecule_counts": json.dumps(r.molecule_counts, sort_keys=True),
                    "final_slab_path": (
                        saturation_xyz_dir(results_dir, mol_label)
                        / FINAL_SATURATED_SLAB_XYZ
                    ).as_posix(),
                }
                for mol_label, r in labeled
            ],
            structure_runs=[
                (mol_label, r.steps, r.final_slab_atoms, lambda sr: sr.winning_molecule)
                for mol_label, r in labeled
            ],
            log_message="Saved multi-mol saturation results to %s",
            system_name=system_name,
        )

    if singles:
        _persist_saturation_run(
            surface_type=surface_type,
            config=config,
            material_type=material_type,
            batches=[
                (sr.steps, {"saturation_molecule": sr.molecule}) for sr in singles
            ],
            summary_rows_factory=lambda results_dir: [
                {
                    "molecule": sr.molecule,
                    "n_molecules_at_saturation": sr.n_molecules_at_saturation,
                    "n_steps": len(sr.steps),
                    "final_slab_path": (
                        saturation_xyz_dir(results_dir, sr.molecule)
                        / FINAL_SATURATED_SLAB_XYZ
                    ).as_posix(),
                }
                for sr in singles
            ],
            structure_runs=[
                (
                    sr.molecule,
                    sr.steps,
                    sr.final_slab_atoms,
                    (lambda _step_result, mol=sr.molecule: mol),
                )
                for sr in singles
            ],
            log_message="Saved saturation results to %s",
            system_name=system_name,
        )

    if write_settings:
        write_run_settings(
            surface_type,
            config,
            n_molecules=len(singles) + sum(len(m.molecules) for m in multis),
            total_steps=sum(len(sr.steps) for sr in singles)
            + sum(len(m.steps) for m in multis),
            n_molecules_at_saturation=sum(
                sr.n_molecules_at_saturation for sr in singles
            )
            + sum(m.n_molecules_at_saturation for m in multis),
        )


def _timing_extra_fields(
    *,
    smiles_file: str,
    n_molecules: int,
    total_configs: int,
    t_ref_s: float,
    t_total_s: float,
) -> dict[str, Any]:
    """Build the input/timing/results block for :func:`write_run_settings`."""
    mol_per_s = n_molecules / t_total_s if t_total_s > 0 else 0.0
    cfg_per_s = total_configs / t_total_s if t_total_s > 0 else 0.0
    return {
        "input": {
            "smiles_file": smiles_file,
            "n_molecules": n_molecules,
        },
        "timing": {
            "reference_energies_s": round(t_ref_s, 3),
            "total_wall_clock_s": round(t_total_s, 3),
            "molecules_per_second": round(mol_per_s, 4),
            "configs_per_second": round(cfg_per_s, 4),
        },
        "results": {
            "total_molecules": n_molecules,
            "total_configurations": total_configs,
        },
    }


def _sanitize_vasp_system_label(text: str) -> str:
    """Strip newlines and VASP INCAR comment/statement separators."""
    cleaned = _VASP_INCAR_UNSAFE_RE.sub(" ", str(text))
    cleaned = " ".join(cleaned.split())
    return cleaned or "system"


def _write_poscar_if_valid(
    atoms: Atoms,
    poscar_path: Path | str,
    *,
    label: str,
) -> bool:
    """Atomically write a VASP5 POSCAR if *atoms* has a valid right-handed cell."""
    cell = atoms.get_cell()
    if not cell_has_volume(cell, positive_only=True):
        reason = (
            "left-handed cell (det < 0) is invalid for VASP POSCAR"
            if cell_has_volume(cell)
            else "cell has zero or non-finite volume"
        )
        logger.warning(
            "Skipping POSCAR write for %s (%s): %s", label, poscar_path, reason
        )
        return False
    atoms_copy = _clean_atoms_for_xyz(atoms)
    _atomic_replace_write(
        Path(poscar_path),
        lambda tmp: atoms_copy.write(str(tmp), format="vasp", vasp5=True, direct=True),
        fsync=False,
    )
    return True


def _write_vasp_inputs(
    atoms: Atoms,
    vasp_dir: Path | str,
    molecule_name: str,
    system_name: str | None = None,
    *,
    config: AdsorptionConfig,
) -> None:
    vasp_path = Path(vasp_dir)
    if not _write_poscar_if_valid(atoms, vasp_path / "POSCAR", label=molecule_name):
        return

    system_label = _sanitize_vasp_system_label(
        f"{molecule_name} on {system_name or 'surface'}"
    )
    incar = (
        f"SYSTEM = {system_label}\n"
        f"ISTART = 0\nICHARG = 2\nENCUT = {config.vasp_encut}\n"
        f"EDIFF = {config.vasp_ediff}\nEDIFFG = {config.vasp_ediffg}\n"
        f"NSW = {config.vasp_nsw}\nIBRION = 2\nISIF = 2\n"
        "LREAL = Auto\nALGO = Normal\nPREC = Normal\n"
        "LWAVE = .FALSE.\nLCHARG = .FALSE.\n"
    )
    _atomic_write_text(vasp_path / "INCAR", incar, fsync=False)

    kp = config.vasp_kpoints
    kpoints = f"Automatic mesh\n0\nGamma\n{kp[0]} {kp[1]} {kp[2]}\n0 0 0\n"
    _atomic_write_text(vasp_path / "KPOINTS", kpoints, fsync=False)


def _clean_atoms_for_xyz(atoms: Atoms) -> Atoms:
    """Return an XYZ-safe copy of *atoms* with calculator and stale metadata removed.

    Dropping the calculator avoids shape mismatches; stale ``adsorbate_info``
    from ASE's fcc111/surface builder is invalid after our transforms.
    """
    atoms_copy = atoms.copy()
    atoms_copy.calc = None
    atoms_copy.info.pop("adsorbate_info", None)
    return atoms_copy


def _write_clean_xyz(atoms: Atoms, filename: Path | str) -> None:
    atoms_copy = _clean_atoms_for_xyz(atoms)
    _atomic_replace_write(
        Path(filename),
        lambda tmp: atoms_copy.write(str(tmp), format="extxyz"),
        fsync=False,
    )


def _write_site_overlay_xyz(
    slab: Atoms,
    positions: np.ndarray | Sequence[Sequence[float]],
    filename: str | Path,
) -> None:
    """Write *slab* with atomic-number-0 markers at *positions* as extxyz."""
    overlay = slab.copy()
    coords = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(coords) > 0:
        overlay.extend(
            Atoms(numbers=np.zeros(len(coords), dtype=int), positions=coords)
        )
    _write_clean_xyz(overlay, str(filename))


def _write_debug_site_overlays(
    slab: Atoms,
    *,
    plugin_xyz: np.ndarray | Sequence[Sequence[float]],
    final_xyz: np.ndarray | Sequence[Sequence[float]],
    xyz_dir: Path | str,
    step: int | None = None,
    molecule_label: str | None = None,
) -> None:
    """Write ``sites_plugin*.xyz`` / ``sites_final*.xyz`` overlays under *xyz_dir*.

    Binding uses unsuffixed names; saturation passes *molecule_label* (the
    molecule name in singles mode or canonical ``combo_label`` in multi-molecule
    mode) and *step* so each run and coverage step keeps its own dump
    (``sites_plugin_{label}_stepNNN.xyz`` / ``sites_final_{label}_stepNNN.xyz``).
    """
    parts: list[str] = []
    if molecule_label is not None:
        safe_label = validate_safe_path_label(
            molecule_label, field_name="molecule_label"
        )
        parts.append(safe_label)
    if step is not None:
        parts.append(f"step{int(step):03d}")
    suffix = f"_{'_'.join(parts)}" if parts else ""
    out = Path(xyz_dir)
    _write_site_overlay_xyz(slab, plugin_xyz, out / f"sites_plugin{suffix}.xyz")
    _write_site_overlay_xyz(slab, final_xyz, out / f"sites_final{suffix}.xyz")


def _write_saturation_step_xyz(
    best: ScreeningResult, mol_dir: Path | str, step: int
) -> None:
    """Write best-slab, energy-tagged, and adsorbate-only XYZ for one saturation step."""
    mol_dir_path = Path(mol_dir)
    lock_dir = (
        mol_dir_path.parent.parent
        if mol_dir_path.parent.name == "xyz_structures"
        else mol_dir_path
    )
    paths = _saturation_step_structure_paths(mol_dir_path, step, best.energy_adsorption)
    primary = paths["step_structure_path"]
    energy_path = Path(paths["step_structure_energy_path"])
    with _results_dir_lock(lock_dir):
        _write_clean_xyz(best.atoms, primary)
        _link_or_copy_replace(primary, energy_path)
        stale_re = re.compile(
            rf"step_{step:03d}_Eads_[-+]?(?:\d+\.\d{{4}}|nan|inf)\.xyz"
        )
        for stale in mol_dir_path.glob(f"step_{step:03d}_Eads_*.xyz"):
            if stale != energy_path and stale_re.fullmatch(stale.name):
                stale.unlink(missing_ok=True)
        adsorbate = best.atoms[best.slab_size :]
        _write_clean_xyz(adsorbate, paths["step_adsorbate_path"])
