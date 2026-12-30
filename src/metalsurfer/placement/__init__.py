"""Placement package: lazy exports for public placement helpers."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._material import material_aware_pbc as material_aware_pbc
    from .generators import (
        distribute_placement_budget as distribute_placement_budget,
    )
    from .generators import (
        enumerate_placement_specs as enumerate_placement_specs,
    )
    from .generators import (
        estimate_placement_spec_capacity as estimate_placement_spec_capacity,
    )
    from .generators import (
        generate_placement_from_spec as generate_placement_from_spec,
    )
    from .generators import (
        generate_placement_from_spec_with_reason as generate_placement_from_spec_with_reason,
    )
    from .geometry import calculate_min_distance as calculate_min_distance
    from .geometry import (
        check_initial_placement_distance as check_initial_placement_distance,
    )
    from .pose import generate_placement_from_pose as generate_placement_from_pose
    from .site_coords import top_layer_mask_by_normal as top_layer_mask_by_normal
    from .site_enumeration import (
        get_symmetry_aware_sites as get_symmetry_aware_sites,
    )
    from .site_enumeration import get_unified_sites as get_unified_sites

_LAZY_EXPORTS: dict[str, str] = {
    "material_aware_pbc": "_material",
    "distribute_placement_budget": "generators",
    "enumerate_placement_specs": "generators",
    "estimate_placement_spec_capacity": "generators",
    "generate_placement_from_spec": "generators",
    "generate_placement_from_spec_with_reason": "generators",
    "calculate_min_distance": "geometry",
    "check_initial_placement_distance": "geometry",
    "generate_placement_from_pose": "pose",
    "top_layer_mask_by_normal": "site_coords",
    "get_symmetry_aware_sites": "site_enumeration",
    "get_unified_sites": "site_enumeration",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    mod = _LAZY_EXPORTS.get(name)
    if mod is not None:
        return getattr(importlib.import_module(f".{mod}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
