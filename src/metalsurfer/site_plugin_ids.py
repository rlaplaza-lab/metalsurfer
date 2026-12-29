"""Site-generator plugin ids and material allowlists (leaf module).

Kept free of ``config`` / ``generators`` imports so ``AdsorptionConfig`` and
``placement.site_plugins`` can share one allowlist without circular imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, get_args

SiteGeneratorSetting = Literal[
    "auto",
    "rolling_probe",
    "voronoi",
    "topology",
]
SidePolicy = Literal["all", "positive", "negative"]
SIDE_POLICY_OPTIONS: tuple[str, ...] = tuple(get_args(SidePolicy))

# Registered plugins (also the AdsorptionConfig / YAML selectable set).
SITE_GENERATORS: tuple[str, ...] = tuple(
    name for name in get_args(SiteGeneratorSetting) if name != "auto"
)

# Material allowlist per plugin id (single source of truth for config validation).
PLUGIN_ALLOWED_MATERIALS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "rolling_probe": frozenset({"slab", "nanoparticle", "porous"}),
        "voronoi": frozenset({"porous"}),
        "topology": frozenset({"slab", "nanoparticle"}),
    }
)
