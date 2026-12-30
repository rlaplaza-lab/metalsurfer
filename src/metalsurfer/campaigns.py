"""High-level campaign APIs for adsorption screening library scripts and workflows."""

import contextvars
import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Literal, cast

from .campaign_schema import CampaignDocument, CampaignKind
from .config import AdsorptionConfig
from .io_results import (
    _timing_extra_fields,
    save_saturation_results,
    save_single_molecule_results,
    save_summary_results,
    screening_run_result,
    setup_directories,
    write_run_settings,
)
from .models import (
    BindingCampaignResult,
    MoleculeCampaignSummary,
    MultiMolSaturationRunResult,
    SaturationCampaignResult,
    SaturationRunResult,
)
from .placement._material import validate_material_type
from .reporting import FailureSummary
from .result_paths import ADSORPTION_ENERGIES_DETAILED_CSV, SATURATION_SUMMARY_CSV
from .surface_prep import Substrate, prepare_substrate
from .surface_prep._surfaces import accept_substrate_for_api
from .workflow import (
    process_molecule,
    process_molecule_bayesian,
    run_saturation_screening,
)
from .workflow.shared import (
    _bootstrap_screening_run,
    _normalize_molecules_input,
    empty_worklist_early_exit,
)

logger = logging.getLogger(__name__)

_CAMPAIGN_PREFLIGHT_SKIP: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "metalsurfer_campaign_preflight_skip", default=None
)


@contextmanager
def _preflight_completed(*, skip_existing: bool = False):
    token = _CAMPAIGN_PREFLIGHT_SKIP.set(bool(skip_existing))
    try:
        yield
    finally:
        _CAMPAIGN_PREFLIGHT_SKIP.reset(token)


def _timing_kwargs_from_run_metadata(
    run_metadata: dict[str, Any],
    molecules: list[tuple[str, str]] | str,
) -> dict[str, Any]:
    """Return timing kwargs for :func:`_write_campaign_run_settings`, or ``{}``."""
    required_keys = ("total_configs", "t_ref_s", "t_total_s")
    if not all(key in run_metadata for key in required_keys):
        if run_metadata:
            logger.warning(
                "Skipping timing metadata: incomplete run_metadata keys %s",
                sorted(run_metadata.keys()),
            )
        return {}
    smiles_file = molecules if isinstance(molecules, str) else "<inline-molecules>"
    return {
        "smiles_file": smiles_file,
        "total_configs": int(run_metadata["total_configs"]),
        "t_ref_s": float(run_metadata["t_ref_s"]),
        "t_total_s": float(run_metadata["t_total_s"]),
    }


def _write_campaign_run_settings(
    surface_type: str,
    config: AdsorptionConfig,
    *,
    campaign: str,
    campaign_kind: CampaignKind,
    mode: Literal["bo", "non_bo"],
    molecule_names: list[str],
    n_configurations: int | None = None,
    smiles_file: str | None = None,
    total_configs: int | None = None,
    t_ref_s: float | None = None,
    t_total_s: float | None = None,
    resolved_configs: dict[str, Any] | None = None,
    merge_resolved_configs: bool = False,
) -> None:
    """Write campaign settings (and optional timing) in one metadata RMW."""
    run_info: dict[str, Any] = {
        "campaign": campaign,
        "campaign_kind": campaign_kind,
        "n_molecules": len(molecule_names),
        "molecules": molecule_names,
        "resolved_configs": resolved_configs or None,
    }
    if n_configurations is not None:
        run_info["n_configurations"] = n_configurations
    if smiles_file is not None:
        if total_configs is None or t_ref_s is None or t_total_s is None:
            raise ValueError(
                "total_configs, t_ref_s, and t_total_s are required when smiles_file is set"
            )
        run_info.update(
            _timing_extra_fields(
                smiles_file=smiles_file,
                n_molecules=len(molecule_names),
                total_configs=total_configs,
                t_ref_s=t_ref_s,
                t_total_s=t_total_s,
            )
        )
    write_run_settings(
        surface_type,
        config,
        merge_resolved_configs=merge_resolved_configs,
        mode=mode,
        **run_info,
    )


def _needs_output_directories(
    config: AdsorptionConfig, *, save_results: bool, write_settings: bool
) -> bool:
    return bool(
        save_results
        or write_settings
        or config.debug_write_sites
        or config.debug_write_initial_placements
    )


def _ensure_campaign_directories(
    *,
    surface_type: str,
    config: AdsorptionConfig,
    save_results: bool = True,
    write_settings: bool = True,
) -> None:
    """Create campaign output directories when artifacts or debug files are enabled."""
    if _needs_output_directories(
        config, save_results=save_results, write_settings=write_settings
    ):
        setup_directories(
            [surface_type],
            write_vasp_inputs=bool(save_results and config.write_vasp_inputs),
        )


def _populate_empty_run_metadata(
    run_metadata_out: dict[str, Any] | None, *, is_saturation: bool
) -> None:
    if run_metadata_out is None:
        return
    meta: dict[str, Any] = {
        "n_molecules": 0,
        "total_configs": 0,
        "t_ref_s": 0.0,
        "t_total_s": 0.0,
    }
    if is_saturation:
        meta["molecules"] = []
    run_metadata_out.update(meta)


def _empty_campaign_result(
    *,
    is_saturation: bool,
    mode: Literal["bo", "non_bo"],
    surface_type: str,
) -> BindingCampaignResult | SaturationCampaignResult:
    if is_saturation:
        return SaturationCampaignResult(mode=mode, surface_type=surface_type, runs=[])
    return BindingCampaignResult(
        mode=mode,
        surface_type=surface_type,
        run_results=[],
        molecule_summaries=[],
        total_configurations=0,
        n_molecules=0,
        t_ref_s=0.0,
        t_total_s=0.0,
    )


def _preflight_worklist(
    molecules: list[tuple[str, str]] | str,
    *,
    is_saturation: bool,
    mode: Literal["bo", "non_bo"],
    surface_type: str,
    config: AdsorptionConfig,
    skip_existing: bool,
    material_type: str,
) -> tuple[
    list[tuple[str, str]] | str,
    bool,
    BindingCampaignResult | SaturationCampaignResult | None,
]:
    """Preflight molecules; return ``(forwarded_molecules, forwarded_skip, empty_result)``."""
    can_forward = (
        (not is_saturation)
        or (not skip_existing)
        or (
            config.saturation_activities is None
            and not isinstance(config.saturation_omega_shift, tuple)
        )
    )
    should_preflight = (
        skip_existing
        or (isinstance(molecules, (list, tuple)) and len(molecules) == 0)
        or isinstance(molecules, str)
    )
    if not should_preflight:
        return molecules, skip_existing, None
    remaining, load_status, _ = _normalize_molecules_input(
        molecules,
        skip_existing=skip_existing,
        surface_type=surface_type,
        skip_saturation_file=(is_saturation and skip_existing),
        multi_molecule_saturation=config.multi_molecule_saturation,
        warn_skipped=can_forward,
        config=config,
        material_type=material_type,
    )
    if empty_worklist_early_exit(
        remaining,
        load_status,
        surface_type=surface_type,
        listed_csv_name=(
            SATURATION_SUMMARY_CSV
            if is_saturation
            else ADSORPTION_ENERGIES_DETAILED_CSV
        ),
    ):
        return (
            remaining,
            False,
            _empty_campaign_result(
                is_saturation=is_saturation, mode=mode, surface_type=surface_type
            ),
        )
    if can_forward:
        return remaining, False, None
    return molecules, skip_existing, None


def _run_binding_campaign(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str,
    mode: Literal["bo", "non_bo"],
    process_fn,
    system_name: str | None,
    save_results: bool,
    write_settings: bool,
    skip_existing: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
) -> BindingCampaignResult:
    substrate = accept_substrate_for_api(substrate, config=config)
    molecule_pairs, load_status, molecules_source = _normalize_molecules_input(
        molecules,
        skip_existing=skip_existing,
        surface_type=surface_type,
        config=config,
        material_type=substrate.material_type,
    )
    if empty_worklist_early_exit(
        molecule_pairs,
        load_status,
        surface_type=surface_type,
        listed_csv_name=ADSORPTION_ENERGIES_DETAILED_CSV,
    ):
        _populate_empty_run_metadata(run_metadata_out, is_saturation=False)
        return cast(
            BindingCampaignResult,
            _empty_campaign_result(
                is_saturation=False, mode=mode, surface_type=surface_type
            ),
        )

    if process_kwargs is None:
        process_kwargs = {}
    t_start = time.perf_counter()
    _ensure_campaign_directories(
        surface_type=surface_type,
        config=config,
        save_results=save_results,
        write_settings=write_settings,
    )
    bootstrap = _bootstrap_screening_run(substrate, molecule_pairs, config)
    slab = bootstrap.slab
    run_results = []
    summaries = []
    failure_summary: dict[str, FailureSummary] = {}
    for smiles, molecule_name in molecule_pairs:
        call_kwargs = {"reference_smiles": smiles, **process_kwargs}
        outcome = process_fn(
            smiles,
            molecule_name,
            slab,
            bootstrap.calculator,
            bootstrap.ref,
            ts_model=bootstrap.ts_model,
            config=config,
            surface_type=surface_type,
            **call_kwargs,
        )
        results = outcome.results
        if outcome.failure_summary:
            failure_summary[molecule_name] = outcome.failure_summary
        summaries.append(MoleculeCampaignSummary.from_results(molecule_name, results))
        if not results:
            continue
        if save_results:
            save_single_molecule_results(
                molecule_name,
                results,
                surface_type=surface_type,
                system_name=system_name,
                config=config,
                material_type=slab.material_type,
                write_csv=False,
            )
        run_results.append(screening_run_result(molecule_name, results))

    if save_results and run_results:
        save_summary_results(
            run_results,
            surface_type=surface_type,
            config=config,
            material_type=slab.material_type,
        )
    total_configurations = sum(len(rr.results) for rr in run_results)
    t_total_s = time.perf_counter() - t_start
    n_molecules = len(molecule_pairs)
    run_stats = {
        "n_molecules": n_molecules,
        "total_configs": total_configurations,
        "t_ref_s": bootstrap.t_ref_s,
        "t_total_s": t_total_s,
    }
    if write_settings:
        _write_campaign_run_settings(
            surface_type,
            config,
            campaign="multi_molecule_binding",
            campaign_kind="adsorption_bo" if mode == "bo" else "adsorption",
            mode=mode,
            molecule_names=[name for _, name in molecule_pairs],
            n_configurations=total_configurations,
            smiles_file=molecules_source,
            total_configs=total_configurations,
            t_ref_s=bootstrap.t_ref_s,
            t_total_s=t_total_s,
        )
    if run_metadata_out is not None:
        run_metadata_out.update(run_stats)
    return BindingCampaignResult(
        mode=mode,
        surface_type=surface_type,
        run_results=run_results,
        molecule_summaries=summaries,
        total_configurations=total_configurations,
        n_molecules=n_molecules,
        t_ref_s=bootstrap.t_ref_s,
        t_total_s=t_total_s,
        failure_summary=failure_summary,
    )


def run_adsorption(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str,
    system_name: str | None = None,
    save_results: bool = True,
    write_settings: bool = True,
    skip_existing: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
) -> BindingCampaignResult:
    """Multi-molecule adsorption screening (non-BO; uses :func:`~metalsurfer.workflow.core.process_molecule`).

    Parameters
    ----------
    substrate:
        Prepared :class:`~metalsurfer.surface_prep.Substrate`. Bare ``Atoms`` are rejected.
    molecules:
        In-memory ``(smiles, name)`` list or path to a CSV with ``smiles`` and ``name`` columns.
    config:
        Screening configuration.
    surface_type:
        Label used to name the ``results_{surface_type}/`` output directory.
    system_name:
        Optional system identifier written into per-molecule XYZ files.
    save_results:
        Whether to write CSV/XYZ output files. VASP bundles require
        ``config.write_vasp_inputs=True``.
    write_settings:
        When True (default), write the full ``run_metadata.json`` (config, campaign
        fields, and timing/counts). Set False to suppress the file.
    skip_existing:
        Skip molecules already listed in ``ADSORPTION_ENERGIES_DETAILED_CSV``
        (in-memory lists and CSV paths).
    run_metadata_out:
        Optional dict to populate with timing and count metadata.
    process_kwargs:
        Extra keyword arguments forwarded to
        :func:`~metalsurfer.workflow.core.process_molecule`.
    """
    return _run_binding_campaign(
        substrate=substrate,
        molecules=molecules,
        config=config,
        surface_type=surface_type,
        mode="non_bo",
        process_fn=process_molecule,
        system_name=system_name,
        save_results=save_results,
        write_settings=write_settings,
        skip_existing=skip_existing,
        run_metadata_out=run_metadata_out,
        process_kwargs=process_kwargs,
    )


def run_adsorption_bo(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str,
    system_name: str | None = None,
    save_results: bool = True,
    write_settings: bool = True,
    skip_existing: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
) -> BindingCampaignResult:
    """Run adsorption with BO-guided placement.

    Same as :func:`run_adsorption`, using
    :func:`~metalsurfer.workflow.bayesian.process_molecule_bayesian`.

    Parameters
    ----------
    substrate
        Prepared :class:`~metalsurfer.surface_prep.Substrate`. Bare ``Atoms`` are rejected.
    molecules
        In-memory ``(smiles, name)`` list or path to a CSV with ``smiles`` and ``name`` columns.
    config
        Screening configuration.
    surface_type
        Label used to name the ``results_{surface_type}/`` output directory.
    system_name
        Optional system identifier written into per-molecule XYZ files.
    save_results
        Whether to write CSV/XYZ output files.
    write_settings
        When True (default), write the full ``run_metadata.json``.
    skip_existing
        Skip molecules already listed in ``ADSORPTION_ENERGIES_DETAILED_CSV``.
    run_metadata_out
        Optional dict to populate with timing and count metadata.
    process_kwargs
        Extra keyword arguments forwarded to
        :func:`~metalsurfer.workflow.bayesian.process_molecule_bayesian`.
    """
    return _run_binding_campaign(
        substrate=substrate,
        molecules=molecules,
        config=config,
        surface_type=surface_type,
        mode="bo",
        process_fn=process_molecule_bayesian,
        system_name=system_name,
        save_results=save_results,
        write_settings=write_settings,
        skip_existing=skip_existing,
        run_metadata_out=run_metadata_out,
        process_kwargs=process_kwargs,
    )


def _save_benchmark_dataset_if_requested(
    results: list[SaturationRunResult | MultiMolSaturationRunResult],
    *,
    surface_type: str,
    config: AdsorptionConfig,
    material_type: str,
) -> None:
    if not config.save_benchmark_dataset:
        return
    flattened = [run for sr in results for run in sr.to_flattened_runs()]
    if flattened:
        save_summary_results(
            flattened,
            surface_type=surface_type,
            config=config,
            material_type=material_type,
            include_structure_paths=False,
        )
    else:
        logger.warning(
            "save_benchmark_dataset=True but no flattened screening runs to write"
        )


_PUBLIC_SATURATION_METADATA_KEYS: tuple[str, ...] = (
    "molecules",
    "n_molecules",
    "total_configs",
    "t_ref_s",
    "t_total_s",
    "resolved_configs",
)


def _run_saturation_campaign(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str,
    mode: Literal["non_bo", "bo"],
    save_results: bool,
    write_settings: bool,
    skip_existing: bool,
    run_metadata_out: dict[str, Any] | None,
    process_kwargs: dict[str, Any] | None = None,
    system_name: str | None = None,
) -> SaturationCampaignResult:
    substrate = accept_substrate_for_api(substrate, config=config)
    preflight_skip = _CAMPAIGN_PREFLIGHT_SKIP.get()
    if preflight_skip is not None:
        forwarded_molecules, forwarded_skip, empty = molecules, skip_existing, None
        merge_resolved_configs = preflight_skip
    else:
        forwarded_molecules, forwarded_skip, empty = _preflight_worklist(
            molecules,
            is_saturation=True,
            mode=mode,
            surface_type=surface_type,
            config=config,
            skip_existing=skip_existing,
            material_type=substrate.material_type,
        )
        merge_resolved_configs = bool(skip_existing)
    if empty is not None:
        _populate_empty_run_metadata(run_metadata_out, is_saturation=True)
        return cast(SaturationCampaignResult, empty)

    local_metadata: dict[str, Any] = {}
    _ensure_campaign_directories(
        surface_type=surface_type,
        config=config,
        save_results=save_results,
        write_settings=write_settings,
    )
    failure_summary: dict[str, FailureSummary] = {}
    results = run_saturation_screening(
        substrate=substrate,
        molecules=forwarded_molecules,
        config=config,
        surface_type=surface_type,
        skip_existing=forwarded_skip,
        failure_summary_out=failure_summary,
        run_metadata_out=local_metadata,
        bo_enabled=(mode == "bo"),
        process_kwargs=process_kwargs,
    )
    if run_metadata_out is not None:
        for key in _PUBLIC_SATURATION_METADATA_KEYS:
            if key in local_metadata:
                run_metadata_out[key] = local_metadata[key]
    runs = cast(
        list[SaturationRunResult | MultiMolSaturationRunResult],
        list(results),
    )
    resolved_configs = local_metadata.get("resolved_configs")
    if save_results:
        save_saturation_results(
            runs,
            surface_type=surface_type,
            config=config,
            material_type=substrate.material_type,
            write_settings=False,
            system_name=system_name,
        )
        _save_benchmark_dataset_if_requested(
            runs,
            surface_type=surface_type,
            config=config,
            material_type=substrate.material_type,
        )
    if write_settings:
        screened_names = local_metadata.get("molecules")
        if isinstance(screened_names, list) and all(
            isinstance(n, str) for n in screened_names
        ):
            molecule_names = list(screened_names)
        else:
            molecule_names = [
                name
                for run in runs
                for name in (
                    run.molecules
                    if isinstance(run, MultiMolSaturationRunResult)
                    else [run.molecule]
                )
            ]
        _write_campaign_run_settings(
            surface_type,
            config,
            campaign="saturation",
            campaign_kind="saturation_bo" if mode == "bo" else "saturation",
            mode=mode,
            molecule_names=molecule_names,
            resolved_configs=(
                resolved_configs if isinstance(resolved_configs, dict) else None
            ),
            merge_resolved_configs=merge_resolved_configs,
            **_timing_kwargs_from_run_metadata(local_metadata, molecules),
        )

    return SaturationCampaignResult(
        mode=mode,
        surface_type=surface_type,
        runs=runs,
        failure_summary=failure_summary,
        t_ref_s=float(local_metadata.get("t_ref_s", 0.0)),
        t_total_s=float(local_metadata.get("t_total_s", 0.0)),
    )


def run_saturation(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str = "manual",
    system_name: str | None = None,
    save_results: bool = True,
    write_settings: bool = True,
    skip_existing: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
) -> SaturationCampaignResult:
    """Sequential saturation (non-BO) until ranking energy Ω ≥ 0 or no valid placements.

    Optional ``saturation_temperature`` / ``saturation_pressure`` /
    ``saturation_activities`` / ``saturation_omega_shift`` set Ω
    (SATP defaults recover electronic E_ads).

    Parameters
    ----------
    substrate:
        Prepared :class:`~metalsurfer.surface_prep.Substrate`. Bare ``Atoms`` are rejected.
    molecules:
        In-memory list or CSV path (``smiles``, ``name`` columns).
    config:
        Screening configuration.
    surface_type:
        Label for the ``results_{surface_type}/`` output directory.
    system_name:
        Optional system identifier written into VASP INCAR headers.
    save_results:
        Whether to write CSV/XYZ output files. VASP bundles require
        ``config.write_vasp_inputs=True``.
    write_settings:
        When True (default), write the full ``run_metadata.json`` (config, campaign
        fields, and timing/counts when available). Set False to suppress the file.
    skip_existing:
        Skip molecules already listed in ``SATURATION_SUMMARY_CSV``.
    run_metadata_out:
        Optional dict populated with timing and count metadata.
    process_kwargs:
        Optional saturation overrides forwarded to
        :func:`~metalsurfer.workflow.run_saturation_screening`. Recognized keys:
        ``base_slab_for_sites_n``, ``base_slab_for_sites``, ``base_slab_for_frozen``.

    Notes
    -----
    With ``save_results`` true, calls :func:`save_saturation_results` with the same ``config``.
    When ``config.save_benchmark_dataset`` is true, also writes
    ``ADSORPTION_ENERGIES_DETAILED_CSV`` from flattened step placements.
    """
    return _run_saturation_campaign(
        substrate=substrate,
        molecules=molecules,
        config=config,
        surface_type=surface_type,
        mode="non_bo",
        save_results=save_results,
        write_settings=write_settings,
        skip_existing=skip_existing,
        run_metadata_out=run_metadata_out,
        process_kwargs=process_kwargs,
        system_name=system_name,
    )


def run_saturation_bo(
    *,
    substrate: Substrate,
    molecules: list[tuple[str, str]] | str,
    config: AdsorptionConfig,
    surface_type: str = "manual",
    system_name: str | None = None,
    save_results: bool = True,
    write_settings: bool = True,
    skip_existing: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
) -> SaturationCampaignResult:
    """Run saturation with BO-guided placement selection.

    Reservoir Ω ranking applies on the shared commit/stop path; single-site
    surrogate labels remain electronic ``E_ads`` (or ``Ω / n`` in joint
    n-tuplet mode with ``saturation_molecules_per_step > 1``).

    Parameters
    ----------
    substrate
        Prepared :class:`~metalsurfer.surface_prep.Substrate`. Bare ``Atoms`` are rejected.
    molecules
        In-memory list or CSV path (``smiles``, ``name`` columns).
    config
        Screening configuration.
    surface_type
        Label for the ``results_{surface_type}/`` output directory.
    system_name
        Optional system identifier written into VASP INCAR headers.
    save_results
        Whether to write CSV/XYZ output files.
    write_settings
        When True (default), write the full ``run_metadata.json``.
    skip_existing
        Skip molecules already listed in ``SATURATION_SUMMARY_CSV``.
    run_metadata_out
        Optional dict populated with timing and count metadata.
    process_kwargs
        Optional saturation overrides (see :func:`run_saturation`).
    """
    return _run_saturation_campaign(
        substrate=substrate,
        molecules=molecules,
        config=config,
        surface_type=surface_type,
        mode="bo",
        save_results=save_results,
        write_settings=write_settings,
        skip_existing=skip_existing,
        run_metadata_out=run_metadata_out,
        process_kwargs=process_kwargs,
        system_name=system_name,
    )


_RUNNERS: dict[str, Callable[..., Any]] = {
    "adsorption": run_adsorption,
    "adsorption_bo": run_adsorption_bo,
    "saturation": run_saturation,
    "saturation_bo": run_saturation_bo,
}


def run_campaign(
    document: CampaignDocument,
    *,
    skip_existing: bool = True,
    save_results: bool = True,
    write_settings: bool = True,
    run_metadata_out: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
    system_name: str | None = None,
) -> Any:
    """Prepare substrate from a YAML campaign document and dispatch the runner.

    Parameters
    ----------
    document:
        Parsed campaign from :func:`~metalsurfer.load_campaign_yaml` or
        :func:`~metalsurfer.campaign_schema.parse_campaign_dict`.
    skip_existing:
        Skip molecules already present in prior result CSVs (default: True).
    save_results:
        Whether to write CSV/XYZ output files (default: True).
    write_settings:
        Whether to write ``run_metadata.json`` (default: True).
    run_metadata_out:
        Optional dict populated with JSON-safe timing and count metadata.
    process_kwargs:
        Optional extra keyword arguments forwarded to the underlying runner.
    system_name:
        Optional system identifier written into VASP INCAR headers.
    """
    material_type = validate_material_type(document.substrate.get("material_type"))
    is_sat = document.campaign in ("saturation", "saturation_bo")
    mode: Literal["bo", "non_bo"] = (
        "bo" if document.campaign.endswith("_bo") else "non_bo"
    )
    forwarded_molecules, forwarded_skip, empty = _preflight_worklist(
        document.molecules,
        is_saturation=is_sat,
        mode=mode,
        surface_type=document.surface_type,
        config=document.config,
        skip_existing=skip_existing,
        material_type=material_type,
    )
    if empty is not None:
        _populate_empty_run_metadata(run_metadata_out, is_saturation=is_sat)
        return empty
    substrate = prepare_substrate(
        **document.substrate,
        config=document.config,
        results_dir=document.results_dir,
    )
    with _preflight_completed(skip_existing=skip_existing):
        return _RUNNERS[document.campaign](
            substrate=substrate,
            molecules=forwarded_molecules,
            config=document.config,
            surface_type=document.surface_type,
            skip_existing=forwarded_skip,
            save_results=save_results,
            write_settings=write_settings,
            run_metadata_out=run_metadata_out,
            process_kwargs=process_kwargs,
            system_name=system_name,
        )
