"""Shared user-facing message literals."""

import logging

from ._logging import warn_once

SKIP_TOPOLOGY_CHECK_WARNING = (
    "skip_topology_check=True: decomposition checks disabled; "
    "results may include decomposed/rearranged structures"
)


def missing_required_column(key: str) -> str:
    return f"missing required column {key!r}"


def could_not_generate_conformers(molecule_name: str) -> str:
    return f"could not generate conformers for {molecule_name}"


def warn_skip_desorption_check(logger: logging.Logger) -> None:
    """Emit the skip_desorption_check warning at most once per process."""
    warn_once(
        logger,
        "config.skip_desorption_check",
        "skip_desorption_check=True: desorption distance checks disabled; "
        "results may include desorbed structures",
    )


def _format_optional_distance(value: float | None) -> str:
    return "auto" if value is None else f"{float(value):.2f}"


def no_accessible_sites_message(
    n_atoms: int,
    *,
    probe_radius: float | None = None,
    void_min_clearance: float | None = None,
    material_type: str,
    unified: bool = False,
) -> str:
    """Format the empty-site warning used by site enumeration / context."""
    prefix = (
        "Unified site detection found no sites" if unified else "No accessible sites"
    )
    return (
        f"{prefix} for {n_atoms}-atom structure "
        f"(probe_radius={_format_optional_distance(probe_radius)}, "
        f"void_min_clearance={_format_optional_distance(void_min_clearance)}, "
        f"material_type={material_type!r})"
    )
