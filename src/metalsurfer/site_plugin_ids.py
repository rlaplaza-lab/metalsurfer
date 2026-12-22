"""Site-generator plugin ids and material allowlists (leaf module).

Kept free of ``config`` / ``generators`` imports so ``AdsorptionConfig`` and
``site_plugins.base`` can share one allowlist without circular imports.
"""

from __future__ import annotations

from typing import Literal, get_args

SiteGeneratorSetting = Literal[
    "auto",
    "rolling_probe",
    "voronoi",
    "topology",
]

# Registered plugins (also the AdsorptionConfig / YAML selectable set).
SITE_GENERATORS: tuple[str, ...] = tuple(
    name for name in get_args(SiteGeneratorSetting) if name != "auto"
)

# Material allowlist per plugin id (single source of truth for config validation).
PLUGIN_ALLOWED_MATERIALS: dict[str, frozenset[str]] = {
    "rolling_probe": frozenset({"slab", "nanoparticle", "porous"}),
    "voronoi": frozenset({"porous"}),
    "topology": frozenset({"slab", "nanoparticle"}),
}
