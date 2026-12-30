"""One-shot placement fill shared by non-BO and BO screening."""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ase import Atoms

from ..config import AdsorptionConfig
from ..models import PlacementDescriptor, PlacementSpec
from ..placement._constants import (
    _CROWDED_SITE_OVERLAP_THRESHOLD,
    _PLACEMENT_RETRY_SEED_STEP,
)
from ..placement.generators import (
    _spec_grid_info,
    _SpecGridInfo,
    enumerate_placement_specs,
    estimate_placement_spec_capacity,
    log_site_sample,
)
from ..placement.pose import _PoseBatchCache, build_pose_batch_cache
from ..placement.site_context import SiteContext
from ..placement.spec_height_policy import (
    _dedupe_same_height_specs,
    _height_interval_family_key,
    _round_grid_float,
    _same_height_key,
)
from .shared import (
    PlacementFailureEvent,
    _materialize_spec_placements,
    require_num_placements,
)

logger = logging.getLogger(__name__)


def placement_spec_key(
    spec: PlacementSpec,
) -> tuple[
    int,
    str,
    int,
    str | None,
    float,
    float,
    float,
    float,
    bool,
    int | None,
]:
    """Hashable identity for excluding known-bad specs on the diversity retry."""
    return (
        spec.conformer_index,
        spec.orientation_type,
        spec.site_index,
        spec.site_type,
        _round_grid_float(spec.z_fraction),
        _round_grid_float(spec.tilt_deg),
        _round_grid_float(spec.azimuth_deg),
        _round_grid_float(spec.azimuth_in_plane_deg),
        bool(spec.face_flip),
        spec.en_atom_index,
    )


@dataclass
class _RetryBans:
    """Reason-aware exclusions for one fill call (never written to SiteContext)."""

    failed_keys: set[tuple] = field(default_factory=set)
    accepted_keys: set[tuple] = field(default_factory=set)
    # (conformer_index, site_index) banned after repeated adsorbate_overlap failures
    crowded_conformer_sites: set[tuple[int, int]] = field(default_factory=set)
    overlap_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    # orientation/tilt families banned when the pose cannot contact at any height
    contact_families: set[tuple] = field(default_factory=set)
    # wall contact shell and other identical centers of mass
    same_height_keys: set[tuple] = field(default_factory=set)
    # accepted dissociative (conformer_index, site_index, rounded z_offset) keys
    seen_dissoc_heights: set[tuple[int, int, float]] = field(default_factory=set)
    site_is_void: Callable[[int], bool] | None = None

    def _void_for(self, spec: PlacementSpec) -> bool | None:
        if self.site_is_void is None:
            return None
        return bool(self.site_is_void(int(spec.site_index)))

    def record_accepted(self, spec: PlacementSpec) -> None:
        self.accepted_keys.add(placement_spec_key(spec))
        self.same_height_keys.add(_same_height_key(spec, is_void=self._void_for(spec)))
        self.overlap_counts.pop((int(spec.conformer_index), int(spec.site_index)), None)

    def record(self, spec: PlacementSpec, reason: str) -> None:
        self.failed_keys.add(placement_spec_key(spec))
        if reason == "adsorbate_overlap":
            self.same_height_keys.add(
                _same_height_key(spec, is_void=self._void_for(spec))
            )
            site_key = (int(spec.conformer_index), int(spec.site_index))
            count = self.overlap_counts.get(site_key, 0) + 1
            self.overlap_counts[site_key] = count
            if count >= _CROWDED_SITE_OVERLAP_THRESHOLD:
                self.crowded_conformer_sites.add(site_key)
            return
        if reason.startswith("insufficient_contact") or reason == "infeasible_pose":
            self.contact_families.add(_height_interval_family_key(spec))
            return
        if reason in ("too_close", "vdw_overlap"):
            self.same_height_keys.add(
                _same_height_key(spec, is_void=self._void_for(spec))
            )

    def allows(self, spec: PlacementSpec) -> bool:
        key = placement_spec_key(spec)
        if key in self.failed_keys or key in self.accepted_keys:
            return False
        if (
            int(spec.conformer_index),
            int(spec.site_index),
        ) in self.crowded_conformer_sites:
            return False
        if _height_interval_family_key(spec) in self.contact_families:
            return False
        return (
            _same_height_key(spec, is_void=self._void_for(spec))
            not in self.same_height_keys
        )


def _filter_pool_by_bans(
    specs: list[PlacementSpec], bans: _RetryBans
) -> list[PlacementSpec]:
    """Drop specs already banned (applied between chunks of the same pool)."""
    if (
        not bans.failed_keys
        and not bans.accepted_keys
        and not bans.crowded_conformer_sites
        and not bans.contact_families
        and not bans.same_height_keys
    ):
        return specs
    return [s for s in specs if bans.allows(s)]


def _resolve_spec_grid_and_capacity(
    *,
    conformers: list[Atoms],
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    smiles: str,
    site_context: SiteContext | None,
    slab_atoms: Atoms,
    material_type: str,
    compute_capacity: bool = True,
) -> tuple[_SpecGridInfo | None, int | None, SiteContext | None]:
    """Resolve ``_SpecGridInfo``, optional enumerable capacity, and effective ``SiteContext``."""
    grid_info = (
        _spec_grid_info(
            conformers,
            slab_for_sites,
            config,
            smiles,
            site_context,
            full_slab=slab_atoms,
            material_type=material_type,
        )
        if conformers
        else None
    )
    resolved_site_context = (
        grid_info.site_context
        if grid_info is not None and grid_info.site_context is not None
        else site_context
    )
    if not compute_capacity:
        return grid_info, None, resolved_site_context
    capacity = max(
        0,
        estimate_placement_spec_capacity(
            conformers,
            slab_for_sites,
            config,
            smiles,
            site_context=resolved_site_context,
            full_slab=slab_atoms,
            grid_info=grid_info,
            material_type=material_type,
        ),
    )
    return grid_info, capacity, resolved_site_context


def _clamp_target_to_capacity(
    *,
    n_target: int,
    config: AdsorptionConfig,
    material_type: str,
    capacity: int | None,
) -> int:
    """Clamp *n_target* to precomputed enumerable *capacity* when enabled."""
    if not config.placement_fill_clamp_to_capacity:
        return n_target
    if capacity is None:
        raise ValueError("capacity must be precomputed when clamping is enabled")
    if capacity >= n_target:
        return n_target
    logger.warning(
        "Placement fill target clamped from %d to %d: enumerable spec "
        "capacity exhausted (material_type=%s)",
        n_target,
        capacity,
        material_type,
    )
    return capacity


def _pool_request_count(
    n_target: int,
    oversample_max: float,
    *,
    capacity: int | None = None,
) -> int:
    """Specs to enumerate: ``n_target * oversample``, optionally capped by capacity."""
    if n_target <= 0:
        return 0
    requested = max(n_target, int(math.ceil(n_target * float(oversample_max))))
    if capacity is None:
        return requested
    return max(0, min(requested, capacity))


@dataclass
class MaterializeFillResult:
    """Outcome of materializing specs up to a target count."""

    combined: list[Atoms]
    placement_ids: list[int]
    descriptors: list[PlacementDescriptor]
    failures: list[PlacementFailureEvent]
    n_attempts: int = 0
    n_specs_attempted: int = 0
    site_context: SiteContext | None = None


def _materialize_pool_in_chunks(
    *,
    specs: Sequence[PlacementSpec],
    n_target: int,
    conformers: list[Atoms],
    slab_atoms: Atoms,
    calculator,
    config: AdsorptionConfig,
    smiles: str,
    site_context: SiteContext | None,
    slab_for_sites: Atoms | None,
    material_type: str,
    combined: list[Atoms],
    placement_ids: list[int],
    descriptors: list[PlacementDescriptor],
    failures: list[PlacementFailureEvent],
    bans: _RetryBans,
    last_spec_by_index: dict[int, PlacementSpec],
    pose_cache: _PoseBatchCache | None = None,
) -> int:
    """Materialize *specs* in chunks up to *n_target*, pruning siblings via *bans*."""
    if n_target <= 0 or not specs:
        return 0
    remaining = list(specs)
    n_attempted = 0
    while remaining and len(combined) < n_target:
        chunk_size = max(1, int(n_target) - len(combined))
        chunk = remaining[:chunk_size]
        remaining = remaining[chunk_size:]
        n_attempted += len(chunk)
        new_combined, new_ids, new_descriptors, new_failures = (
            _materialize_spec_placements(
                specs=chunk,
                conformers=conformers,
                slab_atoms=slab_atoms,
                calculator=calculator,
                config=config,
                smiles=smiles,
                site_context=site_context,
                slab_for_sites=slab_for_sites,
                pose_cache=pose_cache,
                material_type=material_type,
            )
        )
        for fail in new_failures:
            failed_spec = last_spec_by_index.get(fail.placement_id)
            if failed_spec is not None:
                bans.record(failed_spec, str(fail.reason or ""))
        failures.extend(new_failures)

        degenerate_fams: frozenset[tuple] = frozenset()
        if pose_cache is not None:
            with pose_cache.lock:
                if pose_cache.degenerate_families:
                    degenerate_fams = frozenset(pose_cache.degenerate_families)
        bans.contact_families.update(degenerate_fams)

        seen_degen_in_chunk: set[tuple] = set()
        for comb, pid, desc in zip(new_combined, new_ids, new_descriptors, strict=True):
            if len(combined) >= n_target:
                break
            accepted_spec = last_spec_by_index.get(pid)
            if accepted_spec is not None and degenerate_fams:
                fam = _height_interval_family_key(accepted_spec)
                if fam in degenerate_fams:
                    if fam in seen_degen_in_chunk:
                        continue
                    seen_degen_in_chunk.add(fam)
            if desc.orientation_type == "dissociative":
                dissoc_key = (
                    int(desc.conformer_index),
                    int(desc.site_index),
                    _round_grid_float(desc.z_offset),
                )
                if dissoc_key in bans.seen_dissoc_heights:
                    if accepted_spec is not None:
                        bans.contact_families.add(
                            _height_interval_family_key(accepted_spec)
                        )
                    continue
                bans.seen_dissoc_heights.add(dissoc_key)
            combined.append(comb)
            placement_ids.append(pid)
            descriptors.append(desc)
            if accepted_spec is not None:
                bans.record_accepted(accepted_spec)

        remaining = _filter_pool_by_bans(remaining, bans)
    return n_attempted


def _site_is_void_checker(grid_info: _SpecGridInfo | None) -> Callable[[int], bool]:
    """Return a predicate testing whether a site index refers to a void site."""
    sites = (
        grid_info.unique_sites
        if (grid_info is not None and grid_info.use_sites)
        else ()
    )

    def _site_is_void(site_idx: int) -> bool:
        return 0 <= site_idx < len(sites) and sites[site_idx].kind == "void"

    return _site_is_void


def fill_materialized_placements(
    *,
    conformers: list[Atoms],
    slab_for_sites: Atoms,
    config: AdsorptionConfig,
    smiles: str,
    site_context: SiteContext | None,
    slab_atoms: Atoms,
    calculator,
    material_type: str,
    conformer_energies: list[float] | None = None,
) -> MaterializeFillResult:
    """Enumerate an oversized pool once, materialize in chunks, take ``n_target``.

    Pool size is ``min(capacity, n_target * placement_retry_oversample_max)``
    when ``placement_fill_clamp_to_capacity`` is enabled, otherwise
    ``n_target * placement_retry_oversample_max``.
    Specs are materialized in chunks of about ``n_target`` and stop early once
    enough successes exist. Family / overlap bans apply within the pool between
    chunks. When ``placement_retry_enabled``, the first pass is short, and at
    least one spec failed materialization, one diversity round re-enumerates
    excluding those exact failed-spec keys, ``(conformer, site)`` pairs that
    failed with ``adsorbate_overlap``, orientation families after
    ``insufficient_contact_*`` / ``infeasible_pose``, and same-height
    ``z_fraction`` siblings after ``too_close`` / ``vdw_overlap`` (wall
    fractions on the contact shell share that COM; higher fractions stay).
    """
    n_target = require_num_placements(config, "before materializing placements")

    grid_info, capacity_int, resolved_site_context = _resolve_spec_grid_and_capacity(
        conformers=conformers,
        slab_for_sites=slab_for_sites,
        config=config,
        smiles=smiles,
        site_context=site_context,
        slab_atoms=slab_atoms,
        material_type=material_type,
        compute_capacity=bool(config.placement_fill_clamp_to_capacity),
    )
    if grid_info is None:
        return MaterializeFillResult(
            [], [], [], [], n_attempts=0, site_context=resolved_site_context
        )
    effective_target = _clamp_target_to_capacity(
        n_target=n_target,
        config=config,
        material_type=material_type,
        capacity=capacity_int,
    )
    if effective_target <= 0:
        return MaterializeFillResult(
            [], [], [], [], n_attempts=0, site_context=resolved_site_context
        )

    pose_cache = build_pose_batch_cache(
        slab_for_sites,
        conformers,
        full_slab=slab_atoms if len(slab_atoms) > len(slab_for_sites) else None,
    )
    oversample_max = float(config.placement_retry_oversample_max)

    combined: list[Atoms] = []
    placement_ids: list[int] = []
    descriptors: list[PlacementDescriptor] = []
    failures: list[PlacementFailureEvent] = []

    _site_is_void = _site_is_void_checker(grid_info)
    bans = _RetryBans(site_is_void=_site_is_void)
    last_spec_by_index: dict[int, PlacementSpec] = {}
    next_placement_index = 0
    attempts_used = 0
    specs_attempted = 0

    def _filter_failed(spec: PlacementSpec) -> bool:
        if not bans.allows(spec):
            return False
        if config.placement_filter is not None:
            return bool(config.placement_filter(spec))
        return True

    def _enumerate_and_index(
        *, n_request: int, seed: int, exclude_failed: bool
    ) -> list[PlacementSpec]:
        nonlocal next_placement_index
        if n_request <= 0:
            return []
        specs = enumerate_placement_specs(
            conformers,
            slab_for_sites,
            config,
            smiles,
            n_request,
            filter_spec=_filter_failed if exclude_failed else config.placement_filter,
            site_context=resolved_site_context,
            seed=seed,
            full_slab=slab_atoms,
            conformer_energies=conformer_energies,
            grid_info=grid_info,
            material_type=material_type,
        )
        specs = _dedupe_same_height_specs(specs, site_is_void=_site_is_void)
        for spec in specs:
            spec.placement_index = next_placement_index
            next_placement_index += 1
            last_spec_by_index[spec.placement_index] = spec
        return specs

    pool = _enumerate_and_index(
        n_request=_pool_request_count(
            effective_target, oversample_max, capacity=capacity_int
        ),
        seed=config.seed,
        exclude_failed=False,
    )
    sample = pool[:effective_target]
    log_site_sample(grid_info, len(sample), specs=sample)

    def _run_chunks(specs: list[PlacementSpec]) -> None:
        nonlocal attempts_used, specs_attempted
        if not specs:
            return
        attempts_used += 1
        specs_attempted += _materialize_pool_in_chunks(
            specs=specs,
            n_target=effective_target,
            conformers=conformers,
            slab_atoms=slab_atoms,
            calculator=calculator,
            config=config,
            smiles=smiles,
            site_context=resolved_site_context,
            slab_for_sites=slab_for_sites,
            material_type=material_type,
            combined=combined,
            placement_ids=placement_ids,
            descriptors=descriptors,
            failures=failures,
            bans=bans,
            last_spec_by_index=last_spec_by_index,
            pose_cache=pose_cache,
        )

    _run_chunks(pool)

    remaining = effective_target - len(combined)
    if (
        remaining > 0
        and config.placement_retry_enabled
        and (bans.failed_keys or (pool and len(pool) < effective_target))
    ):
        retry_capacity = (
            max(0, capacity_int - len(combined) - len(bans.failed_keys))
            if capacity_int is not None
            else None
        )
        _run_chunks(
            _enumerate_and_index(
                n_request=_pool_request_count(
                    remaining, oversample_max, capacity=retry_capacity
                ),
                seed=config.seed + _PLACEMENT_RETRY_SEED_STEP,
                exclude_failed=True,
            )
        )

    return MaterializeFillResult(
        combined=combined,
        placement_ids=placement_ids,
        descriptors=descriptors,
        failures=failures,
        n_attempts=attempts_used,
        n_specs_attempted=specs_attempted,
        site_context=resolved_site_context,
    )
