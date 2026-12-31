"""Human-readable campaign and run summary formatting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, assert_never

FailureStage = Literal[
    "reference",
    "conformers",
    "placement",
    "generation",
    "optimization",
    "validation",
    "energy_cap",
    "filter",
]

BO_FAILURE_PENALTY_STAGES: tuple[FailureStage, ...] = (
    "generation",
    "optimization",
    "validation",
    "energy_cap",
    "filter",
)

BO_FAILURE_PENALTY_REASONS: tuple[str, ...] = (
    "adsorbate_overlap",
    "contact_distance_too_large",
    "contact_distance_variance_too_high",
    "empty_adsorbate",
    "empty_geometry",
    "fragments_too_close",
    "infeasible_pose",
    "insufficient_contact_atoms",
    "invalid_conformer_index",
    "invalid_dissociative_input",
    "invalid_site_index",
    "no_conformers",
    "no_hollow_site_pairs",
    "no_sites_found",
    "not_dissociable_diatomic",
    "optimizer_returned_none",
    "too_close",
    "too_far",
    "vdw_overlap",
)

BO_FAILURE_PENALTY_KEYS: tuple[str, ...] = (
    *BO_FAILURE_PENALTY_STAGES,
    *BO_FAILURE_PENALTY_REASONS,
)


@dataclass(frozen=True)
class ReferenceFailure:
    """Failure while resolving reference energies."""

    reason: str
    stage: Literal["reference"] = "reference"


@dataclass(frozen=True)
class ConformerFailure:
    """Failure while generating or loading conformers."""

    reason: str
    stage: Literal["conformers"] = "conformers"


_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})


def _freeze_counts(counts: Mapping[str, int]) -> Mapping[str, int]:
    return (
        counts
        if isinstance(counts, MappingProxyType)
        else MappingProxyType(dict(counts))
    )


@dataclass(frozen=True)
class PlacementFailure:
    """Core placement-generation bailout (no valid initial placements)."""

    n_placements_attempted: int
    n_initial_placements: int
    generation_failures: Mapping[str, int] = field(
        default_factory=lambda: _EMPTY_COUNTS
    )
    n_retry_attempts: int | None = None
    stage: Literal["placement"] = "placement"

    def __post_init__(self) -> None:
        """Freeze generation_failures mapping."""
        object.__setattr__(
            self, "generation_failures", _freeze_counts(self.generation_failures)
        )


@dataclass(frozen=True)
class BOPlacementFailure:
    """BO placement/pool bailout before evaluation."""

    n_candidate_specs: int
    n_valid_pool: int
    stage: Literal["placement"] = "placement"


@dataclass(frozen=True)
class OptimizationFailure:
    """All placements failed during batched optimisation."""

    n_placements_attempted: int
    n_initial_placements: int
    n_optimized: int = 0
    n_optimization_failed: int = 0
    validation_failures: Mapping[str, int] = field(
        default_factory=lambda: _EMPTY_COUNTS
    )
    stage: Literal["optimization"] = "optimization"

    def __post_init__(self) -> None:
        """Freeze validation_failures mapping."""
        object.__setattr__(
            self, "validation_failures", _freeze_counts(self.validation_failures)
        )


@dataclass(frozen=True)
class ValidationFailure:
    """Core path: optimised structures all failed validation."""

    n_initial_placements: int
    n_optimized: int
    n_optimization_failed: int
    validation_failures: Mapping[str, int] = field(
        default_factory=lambda: _EMPTY_COUNTS
    )
    stage: Literal["validation"] = "validation"

    def __post_init__(self) -> None:
        """Freeze validation_failures mapping."""
        object.__setattr__(
            self, "validation_failures", _freeze_counts(self.validation_failures)
        )


@dataclass(frozen=True)
class BOValidationFailure:
    """BO path: evaluations produced no valid adsorption results."""

    n_evaluated: int
    n_valid_results: int
    n_candidate_specs: int = 0
    n_valid_pool: int = 0
    stage: Literal["validation"] = "validation"


@dataclass(frozen=True)
class FilterFailure:
    """All results removed by post-optimisation filters."""

    n_before_filter: int
    n_after_filter: int = 0
    stage: Literal["filter"] = "filter"


FailureSummary = (
    ReferenceFailure
    | ConformerFailure
    | PlacementFailure
    | BOPlacementFailure
    | OptimizationFailure
    | ValidationFailure
    | BOValidationFailure
    | FilterFailure
)


def format_failure_summary_text(failure_summary: FailureSummary) -> str:
    """Produce a human-readable multi-line summary from a failure summary.

    Parameters
    ----------
    failure_summary
        Stage-typed failure summary dataclass.
    """
    lines = ["Failure summary:"]
    stage = failure_summary.stage
    lines.append(f"  Stage: {stage}")

    if isinstance(failure_summary, (ReferenceFailure, ConformerFailure)):
        lines.append(f"  Reason: {failure_summary.reason}")
    elif isinstance(failure_summary, PlacementFailure):
        lines.append(
            f"  Placements attempted: {failure_summary.n_placements_attempted}"
        )
        lines.append(f"  Initial placements: {failure_summary.n_initial_placements}")
        if failure_summary.n_retry_attempts is not None:
            lines.append(f"  Retry attempts: {failure_summary.n_retry_attempts}")
        _append_count_lines(
            lines, "  Generation failures:", failure_summary.generation_failures
        )
    elif isinstance(failure_summary, BOPlacementFailure):
        lines.append(f"  Candidate specs: {failure_summary.n_candidate_specs}")
        lines.append(f"  Valid pool: {failure_summary.n_valid_pool}")
    elif isinstance(failure_summary, OptimizationFailure):
        lines.append(
            f"  Placements attempted: {failure_summary.n_placements_attempted}"
        )
        lines.append(f"  Initial placements: {failure_summary.n_initial_placements}")
        if failure_summary.n_optimized or failure_summary.n_optimization_failed:
            lines.append(
                f"  Optimized: {failure_summary.n_optimized} "
                f"({failure_summary.n_optimization_failed} failed)"
            )
        _append_count_lines(
            lines, "  Optimization failures:", failure_summary.validation_failures
        )
    elif isinstance(failure_summary, ValidationFailure):
        lines.append(f"  Initial placements: {failure_summary.n_initial_placements}")
        lines.append(
            f"  Optimized: {failure_summary.n_optimized} "
            f"({failure_summary.n_optimization_failed} failed)"
        )
        lines.append("  Passed validation: 0")
        _append_count_lines(
            lines, "  Validation failures:", failure_summary.validation_failures
        )
    elif isinstance(failure_summary, BOValidationFailure):
        lines.append(f"  Candidate specs: {failure_summary.n_candidate_specs}")
        lines.append(f"  Valid pool: {failure_summary.n_valid_pool}")
        lines.append(f"  BO evaluated: {failure_summary.n_evaluated}")
        lines.append(f"  BO valid results: {failure_summary.n_valid_results}")
    elif isinstance(failure_summary, FilterFailure):
        lines.append(f"  Before filter: {failure_summary.n_before_filter}")
        lines.append(f"  After filter: {failure_summary.n_after_filter}")
    else:
        assert_never(failure_summary)

    return "\n".join(lines)


def format_failures_by_molecule(
    failure_summaries: Mapping[str, FailureSummary],
) -> str:
    """Format per-molecule failure blocks joined by newlines."""
    if not failure_summaries:
        return ""
    lines: list[str] = []
    for molecule_name, summary in failure_summaries.items():
        lines.append(f"Failures for {molecule_name}:")
        lines.append(format_failure_summary_text(summary))
    return "\n".join(lines)


def _append_count_lines(
    lines: list[str], header: str, counts: Mapping[str, int]
) -> None:
    if not counts:
        return
    lines.append(header)
    for reason, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"    {reason}: {count}")


def format_results_saved_line(
    *,
    results_dir: str,
    write_vasp_inputs: bool = False,
) -> str:
    """Format a "Results saved to ..." message.

    Parameters
    ----------
    results_dir
        Path to the results directory.
    write_vasp_inputs
        Whether POSCAR outputs are included.
    """
    suffix = "(XYZ, POSCAR, CSV)" if write_vasp_inputs else "(XYZ, CSV)"
    return f"Results saved to {Path(results_dir).as_posix()}/ {suffix}"


def format_saturation_completion(
    *,
    label: str,
    n_molecules_at_saturation: int,
    n_steps: int,
    results_dir: str,
    write_vasp_inputs: bool = False,
    extra_lines: Sequence[str] = (),
    molecules_at_saturation_label: str = "Molecules at saturation",
    steps_label: str = "Total steps",
) -> str:
    """Format a saturation-run completion message.

    Parameters
    ----------
    label
        Run label.
    n_molecules_at_saturation
        Number of molecules at saturation.
    n_steps
        Total number of saturation steps.
    results_dir
        Path to the results directory.
    write_vasp_inputs
        Whether POSCAR outputs are included.
    extra_lines
        Optional additional indented lines inserted before the results path.
    molecules_at_saturation_label
        Label for the adsorbate-count line.
    steps_label
        Label for the step-count line.
    """
    saved = format_results_saved_line(
        results_dir=results_dir,
        write_vasp_inputs=write_vasp_inputs,
    )
    return "\n".join(
        [
            f"{label} complete:",
            f"  {molecules_at_saturation_label}: {n_molecules_at_saturation}",
            f"  {steps_label}: {n_steps}",
            *extra_lines,
            f"  {saved}",
        ]
    )
