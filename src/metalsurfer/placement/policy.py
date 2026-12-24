"""Sampler policy for batch-based BO placement spec proposals."""

import itertools
import logging
import math
import random
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

from .._logging import warn_once
from .._numeric_defaults import DEFAULT_BOLTZMANN_TEMPERATURE_K, K_B_EV_PER_K
from ..models import PlacementSpec
from ._constants import (
    _AZIMUTH,
    _AZIMUTH_IN_PLANE,
    _EARLY_CAP_WORKING_SET_MULTIPLIER,
    _GRID_BUILD_CAP,
    _MAX_MATERIALIZED_SPECS_CAP,
    _PLACEMENT_GRID_COUNT_SEED,
    _POLICY_BRANCH_SEED_STEP,
    _POLICY_PRIOR_TILT_WEIGHT_PER_DEG,
    _POLICY_PRIOR_Z_FRACTION_TARGET,
    _POLICY_PRIOR_Z_FRACTION_WEIGHT,
    _SITE_NEIGHBOR_ABS_TOL_ANGSTROM,
    _STREAM_DENSE_CAP_MULT,
    _STREAM_DENSE_MIN,
    _STREAM_RANDOM_CAP_MULT,
    _STREAM_RANDOM_MAX_DRAW_FACTOR,
    _STREAM_RANDOM_MIN,
    _TILT_FULL,
    _TILT_PARALLEL,
    _WALL_Z_FRACTIONS,
    _Z_FRACTIONS,
)
from .spec_height_policy import (
    _kept_z_count,
    _kept_z_fractions,
    _round_grid_float,
)

logger = logging.getLogger(__name__)
_grid_axis_key = _round_grid_float


def _is_count_bin(key: str) -> bool:
    """Return True when *key* is a non-negative integer occupancy count label."""
    return str(key).isdigit()


def _clearances_tie(left: float, right: float) -> bool:
    """Whether two non-NaN clearances tie within site-neighbor tolerance."""
    if math.isnan(left) or math.isnan(right):
        return False
    if (left >= 0.0) != (right >= 0.0):
        return False
    if math.isinf(left) or math.isinf(right):
        return bool(math.isinf(left) and math.isinf(right))
    return abs(left - right) <= float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM)


def _best_conformer_index(conformer_weights: Sequence[float] | None) -> int:
    """Index of the highest-weight conformer, or 0 when unweighted."""
    if not conformer_weights:
        return 0
    return max(range(len(conformer_weights)), key=lambda i: conformer_weights[i])


def _site_rank_map(site_order: Sequence[int] | None) -> dict[int, int]:
    """First-seen position of each site in the spanned list."""
    unique = dict.fromkeys(int(site) for site in site_order or ())
    return {site: rank for rank, site in enumerate(unique)}


def _site_axis_key(site_index: int, site_rank: Mapping[int, int]) -> tuple[int, int]:
    """Span rank, then numeric id for sites missing from the span."""
    idx = int(site_index)
    rank = site_rank.get(idx)
    if rank is None:
        return (1, idx)
    return (0, rank)


def _unravel_product_index(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Decode a flat index into ``itertools.product`` coordinates (last axis fastest)."""
    coords: list[int] = []
    rem = int(flat)
    for size in reversed(shape):
        coords.append(rem % size)
        rem //= size
    return tuple(reversed(coords))


def _working_set_flat_indices(n_total: int, cap: int, rng: random.Random) -> list[int]:
    """Product indices: full range when it fits, otherwise a seeded sample."""
    if n_total <= 0 or cap <= 0:
        return []
    if cap >= n_total:
        return list(range(n_total))
    return rng.sample(range(n_total), cap)


def _working_set_cap(n_desired: int, n_total: int | None = None) -> int:
    """Seeded working-set size, optionally clamped to the legal product."""
    desired = min(max(0, int(n_desired)), _MAX_MATERIALIZED_SPECS_CAP)
    cap = min(
        _GRID_BUILD_CAP,
        desired * _EARLY_CAP_WORKING_SET_MULTIPLIER,
    )
    if n_total is None:
        return cap
    return min(cap, n_total if n_total > 0 else 0)


def _bin_sort_key(key: str) -> tuple[int, int | str]:
    """Numeric occupancy counts first, then other bin labels."""
    if _is_count_bin(key):
        return (0, int(key))
    return (1, key)


def _bin_pair_queues(
    n_pairs: int,
    pair_bins: Sequence[str],
    rng: random.Random,
) -> list[deque[int]]:
    """Seeded shuffle inside each bin, bins in deterministic order."""
    groups: dict[str, list[int]] = defaultdict(list)
    for pair in range(int(n_pairs)):
        key = str(pair_bins[pair]) if pair < len(pair_bins) else "none"
        groups[key].append(pair)
    queues: list[deque[int]] = []
    for key in sorted(groups, key=_bin_sort_key):
        items = groups[key]
        rng.shuffle(items)
        queues.append(deque(items))
    return queues


def _bins_are_occupancy_counts(pair_bins: Sequence[str], n_pairs: int) -> bool:
    """Report whether every *pair_bins* label is a numeric occupancy count.

    Every label must be numeric. One distinct count still rotates binding
    modes before extra tilts.
    """
    if int(n_pairs) <= 0:
        return False
    seen: set[str] = set()
    for pair in range(int(n_pairs)):
        seen.add(str(pair_bins[pair]) if pair < len(pair_bins) else "none")
    return bool(seen) and all(_is_count_bin(key) for key in seen)


def _spread_pair_orientation_flats(
    leading_size: int,
    n_pairs: int,
    pair_bins: Sequence[str],
    cap: int,
    rng: random.Random,
) -> list[int]:
    """One seeded orientation per pair, bins alternating, until *cap* fills."""
    pair_order = _drain_round_robin(_bin_pair_queues(n_pairs, pair_bins, rng))
    n_lead = int(leading_size)
    if not pair_order or n_lead <= 0 or cap <= 0:
        return []
    pair_order = pair_order[:cap]
    per_pair = min(n_lead, math.ceil(cap / len(pair_order)))
    leads_left: dict[int, list[int]] = {}
    for pair in pair_order:
        draws = [
            rng.randrange(i * n_lead // per_pair, (i + 1) * n_lead // per_pair)
            for i in range(per_pair)
        ]
        rng.shuffle(draws)
        leads_left[pair] = draws
    flats: list[int] = []
    while len(flats) < cap:
        progressed = False
        for pair in pair_order:
            queue = leads_left[pair]
            if not queue:
                continue
            lead = queue.pop()
            flats.append(int(lead) * int(n_pairs) + int(pair))
            progressed = True
            if len(flats) >= cap:
                return flats
        if not progressed:
            break
    return flats


def _open_nonnegative(value: float) -> bool:
    """Return whether *value* is a non-overlapping clearance (finite or ``+inf``)."""
    return (not math.isnan(value)) and float(value) >= 0.0


def _bundle_sort_key(item: tuple[bool, float, list[int]]) -> tuple[int, float, int]:
    """Open substrate sites first (``+inf`` clearest), then ligands, then overlaps."""
    is_ligand, clearance, pairs = item
    pair = int(pairs[0])
    if not is_ligand and _open_nonnegative(clearance):
        return (0, -float(clearance), pair)
    if is_ligand:
        return (1, float("inf") if math.isnan(clearance) else -float(clearance), pair)
    return (2, 0.0 if math.isnan(clearance) else -float(clearance), pair)


def _stored_pair_clearance(
    pair: int,
    pair_clearances: Sequence[float] | None,
) -> float:
    """Clearance of *pair*. An unranked catalog ties every site at zero."""
    if pair_clearances is None or pair >= len(pair_clearances):
        return 0.0
    return float(pair_clearances[pair])


def _occupancy_type_bundles(
    n_pairs: int,
    pair_bins: Sequence[str],
    pair_sites: Sequence[int] | None,
    pair_types: Sequence[str] | None,
    pair_clearances: Sequence[float] | None,
    pair_is_ligand: Sequence[bool] | None = None,
) -> tuple[dict[str, dict[str, list[tuple[bool, float, list[int]]]]], list[str]] | None:
    """Group height pairs by occupancy count and site type.

    Returns None when the bins are not occupancy counts. Within a type, open
    substrate sites come first (clearest first, including ``+inf`` far-side
    sites), followed by ligand sites and overlaps.
    """
    if not _bins_are_occupancy_counts(pair_bins, n_pairs):
        return None
    raw: dict[tuple[str, str], list[tuple[bool, float, list[int]]]] = defaultdict(list)
    current_site: int | None = None
    current_key: tuple[str, str] | None = None
    current_pairs: list[int] = []

    def _store(key: tuple[str, str], pairs: list[int]) -> None:
        first = int(pairs[0])
        is_lig = bool(
            pair_is_ligand is not None
            and first < len(pair_is_ligand)
            and pair_is_ligand[first]
        )
        raw[key].append((is_lig, _stored_pair_clearance(first, pair_clearances), pairs))

    for pair in range(int(n_pairs)):
        site = (
            int(pair_sites[pair])
            if pair_sites is not None and pair < len(pair_sites)
            else pair
        )
        site_type = (
            str(pair_types[pair])
            if pair_types is not None and pair < len(pair_types)
            else "none"
        )
        key = (
            str(pair_bins[pair]) if pair < len(pair_bins) else "none",
            site_type,
        )
        if current_key is None or site != current_site or key != current_key:
            if current_pairs and current_key is not None:
                _store(current_key, current_pairs)
            current_site = site
            current_key = key
            current_pairs = [pair]
            continue
        current_pairs.append(pair)
    if current_pairs and current_key is not None:
        _store(current_key, current_pairs)

    by_count: dict[str, dict[str, list[tuple[bool, float, list[int]]]]] = {}
    counts_order: list[str] = []
    for count, site_type in sorted(
        raw, key=lambda item: (_bin_sort_key(item[0]), item[1])
    ):
        typed = by_count.setdefault(count, {})
        typed[site_type] = sorted(raw[(count, site_type)], key=_bundle_sort_key)
        if count not in counts_order:
            counts_order.append(count)
    return by_count, counts_order


def _first_open_substrate_bundle(
    entries: Sequence[tuple[bool, float, list[int]]],
) -> tuple[float, list[int]] | None:
    """Clearest open non-ligand bundle, or None when every substrate site is blocked."""
    for is_ligand, clearance, pairs in entries:
        if not is_ligand and _open_nonnegative(clearance):
            return clearance, pairs
    return None


def _count_contact_representatives(
    by_count: Mapping[str, Mapping[str, Sequence[tuple[bool, float, list[int]]]]],
    counts_order: Sequence[str],
) -> list[tuple[str, float, list[int]]]:
    """One open substrate contact bundle per occupancy count.

    The opening type rotates across counts. Ligand sites do not take a
    substrate contact slot. A count with no open substrate site is skipped.
    """
    winners: list[tuple[str, float, list[int]]] = []
    for index, count in enumerate(counts_order):
        types = sorted(by_count[count])
        if not types:
            continue
        rotated = types[index % len(types)]
        chosen = _first_open_substrate_bundle(by_count[count][rotated])
        if chosen is None:
            for site_type in types:
                chosen = _first_open_substrate_bundle(by_count[count][site_type])
                if chosen is not None:
                    break
        if chosen is None:
            continue
        clearance, pairs = chosen
        winners.append((str(count), float(clearance), list(pairs)))
    return winners


def _other_type_contact_columns(
    by_count: Mapping[str, Mapping[str, Sequence[tuple[bool, float, list[int]]]]],
    winners: Sequence[tuple[str, float, list[int]]],
    reserved_pairs: set[int],
) -> list[deque[int]]:
    """Clearest open substrate contact of each remaining site type, one column per count."""
    columns: list[deque[int]] = []
    for count, _clearance, pairs in winners:
        winner_pair = int(pairs[0])
        column: deque[int] = deque()
        for site_type in sorted(by_count[count]):
            found = _first_open_substrate_bundle(by_count[count][site_type])
            if found is None:
                continue
            pair = int(found[1][0])
            if pair == winner_pair or pair in reserved_pairs:
                continue
            column.append(pair)
        columns.append(column)
    return columns


def _working_set_pair_round_robin(
    leading_size: int,
    n_pairs: int,
    pair_bins: Sequence[str],
    cap: int,
    rng: random.Random,
    pair_sites: Sequence[int] | None = None,
    pair_types: Sequence[str] | None = None,
    pair_clearances: Sequence[float] | None = None,
    pair_is_ligand: Sequence[bool] | None = None,
) -> list[int]:
    """Capped flats. One contact per occupancy count, then the other site types.

    A bare site-type catalog keeps one seeded orientation per pair. Under
    coverage the first wave is one upright contact per count, rotating site
    type so a short draw is not all atops. Clearance ties of that winner come
    next, then the clearest open substrate contact of each other site type.
    Extra heights, tilts, and azimuths follow those contacts. Ligand sites do
    not take a substrate contact slot while a real substrate site is open.
    """
    n_last = int(n_pairs)
    n_lead = int(leading_size)
    n_total = n_lead * n_last
    if n_total <= 0 or cap <= 0:
        return []
    if cap >= n_total:
        return list(range(n_total))
    grouped = _occupancy_type_bundles(
        n_last,
        pair_bins,
        pair_sites,
        pair_types,
        pair_clearances,
        pair_is_ligand,
    )
    if grouped is None:
        return _spread_pair_orientation_flats(n_lead, n_last, pair_bins, cap, rng)
    by_count, counts_order = grouped

    flats: list[int] = []
    emitted: set[tuple[int, int]] = set()

    def _emit(pair: int, lead: int) -> bool:
        if len(flats) >= cap:
            return False
        key = (int(pair), int(lead))
        if key in emitted:
            return True
        flats.append(int(lead) * n_last + int(pair))
        emitted.add(key)
        return len(flats) < cap

    winners = _count_contact_representatives(by_count, counts_order)
    for _count, _clearance, pairs in winners:
        if not _emit(pairs[0], 0):
            return flats

    tie_queues: list[deque[list[int]]] = []
    for count, clearance, pairs in winners:
        winner_pair = pairs[0]
        typed_ties: list[deque[list[int]]] = []
        for site_type in sorted(by_count[count]):
            ties = deque(
                entry_pairs
                for entry_is_lig, entry_clear, entry_pairs in by_count[count][site_type]
                if not entry_is_lig
                and entry_pairs[0] != winner_pair
                and _clearances_tie(entry_clear, clearance)
            )
            if ties:
                typed_ties.append(ties)
        tie_queues.append(deque(_drain_round_robin(typed_ties)))
    for bundle in _drain_round_robin(tie_queues):
        if not _emit(bundle[0], 0):
            return flats

    reserved = {int(pairs[0]) for _count, _clearance, pairs in winners}
    reserved.update(pair for pair, lead in emitted if lead == 0)
    for pair in _drain_round_robin(
        _other_type_contact_columns(by_count, winners, reserved)
    ):
        if not _emit(pair, 0):
            return flats

    for _count, _clearance, pairs in winners:
        for pair in pairs[1:]:
            if not _emit(pair, 0):
                return flats

    def _bundle_unemitted(pairs: Sequence[int]) -> Iterator[tuple[int, int]]:
        for orient in range(n_lead):
            for pair in pairs:
                item = (int(pair), int(orient))
                if item not in emitted:
                    yield item

    streams: deque[Iterator[tuple[int, int]]] = deque(
        _bundle_unemitted(pairs)
        for count in counts_order
        for site_type in sorted(by_count[count])
        for _is_lig, _clearance, pairs in by_count[count][site_type]
    )
    while len(flats) < cap and streams:
        stream = streams.popleft()
        nxt = next(stream, None)
        if nxt is None:
            continue
        if not _emit(nxt[0], nxt[1]):
            return flats
        streams.append(stream)
    return flats


def _ensure_bin_pair_flats(
    flats: Sequence[int],
    *,
    pair_bins: Sequence[str],
    n_pairs: int,
    pair_axis_stride: int,
    cap: int,
    rng: random.Random,
    pair_sites: Sequence[int] | None = None,
    pair_types: Sequence[str] | None = None,
    pair_clearances: Sequence[float] | None = None,
    pair_is_ligand: Sequence[bool] | None = None,
    forced_offset: int = 0,
) -> list[int]:
    """Prepend contact flats so every count and site type survives the cap.

    Bare catalogs keep one zero-lead flat per bin. Under coverage each
    occupancy count reserves its rotated substrate contact, then one open
    contact per other site type. Ligand sites are not reserved. Contacts stay
    ahead of the random fill and are truncated to *cap*.
    """
    if cap <= 0 or n_pairs <= 0:
        return []
    grouped = _occupancy_type_bundles(
        int(n_pairs),
        pair_bins,
        pair_sites,
        pair_types,
        pair_clearances,
        pair_is_ligand,
    )
    if grouped is None:
        forced_pairs = [
            int(queue[0])
            for queue in _bin_pair_queues(int(n_pairs), pair_bins, rng)
            if queue
        ]
    else:
        by_count, counts_order = grouped
        winners = _count_contact_representatives(by_count, counts_order)
        forced_pairs = [int(pairs[0]) for _count, _clearance, pairs in winners]
        forced_pairs.extend(
            _drain_round_robin(
                _other_type_contact_columns(by_count, winners, set(forced_pairs))
            )
        )
    forced = [
        int(pair) * int(pair_axis_stride) + int(forced_offset) for pair in forced_pairs
    ]
    return list(dict.fromkeys([*forced, *[int(flat) for flat in flats]]))[:cap]


def _apportion_conformer_draws(
    cap: int,
    weights: Sequence[float],
    max_per_conformer: int,
) -> list[int]:
    """Hamilton apportionment of *cap* draws across conformers, capped at *max_per_conformer*."""
    n_conf = len(weights)
    if cap <= 0 or max_per_conformer <= 0 or n_conf == 0:
        return [0] * n_conf
    pos_w = [max(0.0, float(w)) for w in weights]
    if sum(pos_w) <= 0.0:
        pos_w = [1.0] * n_conf
    counts = [0] * n_conf
    remaining = min(int(cap), n_conf * max_per_conformer)
    active = [i for i in range(n_conf) if pos_w[i] > 0.0]
    while remaining > 0 and active:
        w_sum = sum(pos_w[i] for i in active)
        exact = {i: remaining * pos_w[i] / w_sum for i in active}
        added = 0
        for i in active:
            take = min(max_per_conformer - counts[i], int(exact[i]))
            counts[i] += take
            added += take
        remaining -= added
        active = [i for i in active if counts[i] < max_per_conformer]
        if remaining > 0 and added == 0 and active:
            active.sort(key=lambda i: (-(exact[i] - int(exact[i])), -pos_w[i], i))
            for i in active[:remaining]:
                counts[i] += 1
            break
    return counts


def _weighted_conformer_working_set_flats(
    n_total: int,
    n_conformers: int,
    cap: int,
    rng: random.Random,
    conformer_weights: Sequence[float],
    *,
    flat_from_single: Callable[[int, int], int] | None = None,
) -> list[int]:
    """Sample up to *cap* flats apportioned across conformers by *conformer_weights*."""
    if n_total <= cap or n_conformers <= 1 or len(conformer_weights) != n_conformers:
        return _working_set_flat_indices(n_total, cap, rng)
    n_per_conf = n_total // n_conformers
    flats = [
        (
            idx * n_conformers + ci
            if flat_from_single is None
            else flat_from_single(idx, ci)
        )
        for ci, k in enumerate(
            _apportion_conformer_draws(cap, conformer_weights, n_per_conf)
        )
        if k > 0
        for idx in _working_set_flat_indices(n_per_conf, k, rng)
    ]
    rng.shuffle(flats)
    return flats[:cap]


def _weighted_or_round_robin_flats(
    *,
    leading_size: int,
    n_pairs: int,
    n_conformers: int,
    conformer_fastest: bool,
    cap: int,
    rng: random.Random,
    pair_bins: Sequence[str],
    pair_sites: Sequence[int],
    pair_types: Sequence[str],
    pair_clearances: Sequence[float] | None,
    pair_is_ligand: Sequence[bool] | None,
    best_conformer_index: int = 0,
    conformer_weights: Sequence[float] | None = None,
) -> list[int]:
    """Build working-set flats for conformer-weighted or unweighted branches."""
    if conformer_fastest:
        n_total = int(leading_size) * int(n_pairs)
        flats = (
            _weighted_conformer_working_set_flats(
                n_total, n_conformers, cap, rng, conformer_weights
            )
            if conformer_weights is not None
            else _working_set_flat_indices(n_total, cap, rng)
        )
        return _ensure_bin_pair_flats(
            flats,
            pair_bins=pair_bins,
            n_pairs=n_pairs,
            pair_axis_stride=n_conformers,
            cap=cap,
            rng=rng,
            pair_sites=pair_sites,
            pair_types=pair_types,
            pair_clearances=pair_clearances,
            pair_is_ligand=pair_is_ligand,
            forced_offset=best_conformer_index,
        )
    return _working_set_pair_round_robin(
        leading_size,
        n_pairs,
        pair_bins,
        cap,
        rng,
        pair_sites=pair_sites,
        pair_types=pair_types,
        pair_clearances=pair_clearances,
        pair_is_ligand=pair_is_ligand,
    )


def _drain_round_robin[T](queues: Sequence[deque[T]]) -> list[T]:
    """Pop one item from each non-empty queue until every queue is empty."""
    drained: list[T] = []
    while True:
        progressed = False
        for queue in queues:
            if queue:
                drained.append(queue.popleft())
                progressed = True
        if not progressed:
            break
    return drained


def _parallel_aip_values(tilt: float) -> tuple[float, ...]:
    """In-plane azimuth values at *tilt* for parallel placements.

    At tilt=0, azimuth and azimuth_in_plane both rotate about the surface
    normal and commute, so only one in-plane angle (0) is kept. Single source
    of truth for both :func:`max_batch_placement_specs` and the flat-aromatic
    builder branch.
    """
    return (0.0,) if float(tilt) == 0.0 else _AZIMUTH_IN_PLANE


def _parallel_tilt_aip_counts() -> list[int]:
    """Return in-plane azimuth counts for each parallel tilt."""
    return [len(_parallel_aip_values(tl)) for tl in _TILT_PARALLEL]


def _site_z_pairs(
    site_list: Sequence[int],
    z_for_site: Callable[[int], Sequence[float]],
) -> list[tuple[int, float]]:
    """Legal ``(site, z)`` pairs in span order, shells in grid order on a site."""
    return [(int(site), float(z)) for site in site_list for z in z_for_site(int(site))]


def _kept_z_total(
    site_indices: list[int],
    site_type_for_index: Callable[[int], str | None] | None,
    *,
    site_is_void_for_index: Callable[[int], bool] | None = None,
) -> int:
    """Sum of kept ``z_fraction`` samples over *site_indices*."""
    indices = site_indices if site_indices else [-1]
    if site_type_for_index is None and site_is_void_for_index is None:
        return len(indices) * len(_Z_FRACTIONS)
    return sum(
        _kept_z_count(
            None if site_type_for_index is None else site_type_for_index(int(i)),
            is_void=(
                False
                if site_is_void_for_index is None
                else bool(site_is_void_for_index(int(i)))
            ),
        )
        for i in indices
    )


def _flat_aromatic_parallel_total(*, n_conformers: int, n_site_z: int) -> int:
    """Return parallel flat-aromatic combo count (product×aip generator)."""
    n_aips = _parallel_tilt_aip_counts()
    return n_conformers * 2 * len(_AZIMUTH) * int(n_site_z) * sum(n_aips)


def _unravel_parallel_flat(
    flat: int,
    *,
    n_conformers: int,
    site_z_pairs: Sequence[tuple[int, float]],
    conformer_fastest: bool,
) -> tuple[int, bool, float, float, float, float, int]:
    """Decode parallel flat index to ``(ci, ff, tilt, az, zf, aip, site)``.

    Unweighted order matches
    ``product(ci, ff, tilt, az, pair)`` then ``aip`` (aip fastest).
    Weighted order matches
    ``product(ff, tilt, az, pair, ci)`` then ``aip``.
    *site_z_pairs* is the legal height axis, in span order.
    """
    n_aips = _parallel_tilt_aip_counts()
    n_az = len(_AZIMUTH)
    n_pairs = len(site_z_pairs)
    n_ff = 2
    per_tilt = [n_az * n_pairs * na for na in n_aips]
    block_tilt_sum = sum(per_tilt)
    rem = int(flat)
    if conformer_fastest:
        block_ff = block_tilt_sum * n_conformers
        ff_i = rem // block_ff
        rem %= block_ff
        tl_i = 0
        for i, chunk_base in enumerate(per_tilt):
            chunk = chunk_base * n_conformers
            if rem < chunk:
                tl_i = i
                break
            rem -= chunk
        na = n_aips[tl_i]
        block_az = n_pairs * n_conformers * na
        az_i = rem // block_az
        rem %= block_az
        block_pair = n_conformers * na
        pair_i = rem // block_pair
        rem %= block_pair
        ci = rem // na
        aip_i = rem % na
    else:
        block_ci = n_ff * block_tilt_sum
        ci = rem // block_ci
        rem %= block_ci
        ff_i = rem // block_tilt_sum
        rem %= block_tilt_sum
        tl_i = 0
        for i, chunk in enumerate(per_tilt):
            if rem < chunk:
                tl_i = i
                break
            rem -= chunk
        na = n_aips[tl_i]
        block_az = n_pairs * na
        az_i = rem // block_az
        rem %= block_az
        pair_i = rem // na
        aip_i = rem % na
    tl = float(_TILT_PARALLEL[tl_i])
    aips = _parallel_aip_values(tl)
    site, zf = site_z_pairs[pair_i]
    return (
        int(ci),
        bool(ff_i),
        tl,
        float(_AZIMUTH[az_i]),
        float(zf),
        float(aips[aip_i]),
        int(site),
    )


def _flat_aromatic_branch_capacities(
    *,
    n_conformers: int,
    n_binders: int,
    z_total: int,
) -> tuple[int, int]:
    """Uncapped ``(parallel, EN-down)`` flat-aromatic grid sizes.

    *z_total* is the sum of kept ``z_fraction`` samples over sites (wall sites
    omit fractions below the contact shell). The parallel in-plane collapse
    matches :func:`_parallel_aip_values`.
    """
    parallel = _flat_aromatic_parallel_total(
        n_conformers=n_conformers, n_site_z=z_total
    )
    en_down = (
        n_conformers
        * max(n_binders, 1)
        * len(_TILT_FULL)
        * len(_AZIMUTH)
        * int(z_total)
    )
    return parallel, en_down


def max_batch_placement_specs(
    *,
    n_conformers: int,
    site_indices: list[int],
    n_binders: int,
    flat_aromatic: bool,
    dissociative: bool = False,
    n_hollow_pairs: int = 0,
    shape: str = "round",
    asymmetric_linear: bool = False,
    site_type_for_index: Callable[[int], str | None] | None = None,
    site_is_void_for_index: Callable[[int], bool] | None = None,
) -> int:
    """Closed-form count of policy-grid specs (per-branch clamp at ``_GRID_BUILD_CAP``).

    Mirrors the *uncapped* grids of :func:`build_batch_placement_specs`; the
    builder additionally applies working-set caps (``filter_spec``, early-cap
    multiplier), so the estimate is an upper bound per branch.

    Parameters
    ----------
    n_conformers
        Number of conformers.
    site_indices
        List of available site indices.
    n_binders
        Number of binding atoms.
    flat_aromatic
        Whether the molecule is flat and aromatic.
    dissociative
        Whether dissociative placement is enabled.
    n_hollow_pairs
        Number of hollow site pairs for dissociative placement.
    shape
        Molecular shape (``"atomic"``, ``"linear"``, ``"flat"``, ``"round"``).
    asymmetric_linear
        Whether a linear molecule has distinct ends (e.g. CO, NO, HCN).
    site_type_for_index
        When set, wall sites count only the contact shell and above. Omitted,
        the count is the full grid (an upper bound).
    site_is_void_for_index
        When set, void sites keep the full ``z_fraction`` axis (matches pose).
    """
    z_total = _kept_z_total(
        site_indices,
        site_type_for_index,
        site_is_void_for_index=site_is_void_for_index,
    )

    if dissociative:
        if n_hollow_pairs <= 0:
            return 0
        return min(n_hollow_pairs * len(_WALL_Z_FRACTIONS), _GRID_BUILD_CAP)

    if flat_aromatic:
        parallel, en_down = _flat_aromatic_branch_capacities(
            n_conformers=n_conformers, n_binders=n_binders, z_total=z_total
        )
        return min(parallel, _GRID_BUILD_CAP) + min(en_down, _GRID_BUILD_CAP)

    if shape == "atomic":
        return min(n_conformers * z_total, _GRID_BUILD_CAP)

    n_ff = 2 if (shape == "linear" and asymmetric_linear) else 1
    n_bind = max(n_binders, 1) if shape != "linear" else 1
    return min(
        n_conformers * n_bind * n_ff * len(_TILT_FULL) * len(_AZIMUTH) * z_total,
        _GRID_BUILD_CAP,
    )


def _spec_prior_key(
    spec: PlacementSpec,
    tie: float,
    *,
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
) -> tuple[float, float]:
    """Sort key for soft physical priors: lower score is preferred.

    Prefers milder absolute tilt and ``z_fraction`` near *z_fraction_target*.
    *tie* breaks remaining ties deterministically (seeded shuffle rank).
    Site-index diversity for porous materials is handled by by-site round-robin
    in :func:`_stratified_sample`, not here.
    """
    tilt_pen = abs(float(spec.tilt_deg)) * _POLICY_PRIOR_TILT_WEIGHT_PER_DEG
    z_pen = (
        abs(float(spec.z_fraction) - float(z_fraction_target))
        * _POLICY_PRIOR_Z_FRACTION_WEIGHT
    )
    return (tilt_pen + z_pen, tie)


def _boltzmann_weights(
    energies: list[float],
    temperature: float,
) -> list[float] | None:
    """Deterministic Boltzmann weights ``exp(-(E_i - E_min) / (k_B * T))``.

    Returns ``None`` when weighting is not meaningful (non-positive/non-finite
    *temperature*, fewer than two finite energies, or all finite energies equal),
    which the caller treats as "fall back to the uniform draw". Non-finite
    entries get weight ``0.0``: they are not dropped, they simply sort behind
    every finite conformer in the proportional allocation.
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        return None

    finite = [(i, float(e)) for i, e in enumerate(energies) if math.isfinite(e)]
    if len(energies) < 2 or not finite:
        return None
    has_non_finite = len(finite) < len(energies)

    finite_values = [e for _i, e in finite]
    e_min = min(finite_values)
    if max(finite_values) - e_min <= 0.0:
        if not has_non_finite:
            # Degenerate (all equal, e.g. unscored conformers): uniform is exact.
            return None
        weights = [0.0] * len(energies)
        for i, _e in finite:
            weights[i] = 1.0
        return weights

    kt = K_B_EV_PER_K * temperature
    weights = [0.0] * len(energies)
    for i, energy in finite:
        # Exponent is <= 0 by construction, so exp() cannot overflow.
        weights[i] = math.exp(-(energy - e_min) / kt)
    return weights


def resolve_conformer_weights(
    *,
    n_conformers: int,
    conformer_energies: list[float] | None,
    conformer_weighting: str = "uniform",
    boltzmann_temperature: float = DEFAULT_BOLTZMANN_TEMPERATURE_K,
) -> list[float] | None:
    """Resolve the per-conformer prior, or ``None`` for the uniform draw.

    Logs the reason whenever ``"boltzmann"`` was requested but the inputs cannot
    support it, so a silently uniform run is always explained.

    Parameters
    ----------
    n_conformers
        Number of conformers.
    conformer_energies
        Optional list of conformer energies (eV).
    conformer_weighting
        Weighting scheme (``"uniform"`` or ``"boltzmann"``).
    boltzmann_temperature
        Temperature for Boltzmann weighting (K).
    """
    if conformer_weighting != "boltzmann":
        return None
    if n_conformers < 2:
        return None
    if conformer_energies is None:
        warn_once(
            logger,
            "boltzmann:no-energies",
            "conformer_weighting='boltzmann' but no conformer energies were "
            "supplied; using the uniform conformer draw",
        )
        return None
    if len(conformer_energies) != n_conformers:
        warn_once(
            logger,
            "boltzmann:len-mismatch",
            "conformer_weighting='boltzmann': %d energies for %d conformers; "
            "using the uniform conformer draw",
            len(conformer_energies),
            n_conformers,
        )
        return None
    if not all(math.isfinite(float(e)) for e in conformer_energies):
        warn_once(
            logger,
            "boltzmann:non-finite",
            "conformer_weighting='boltzmann': non-finite conformer energies; "
            "affected conformers are de-prioritised (weight 0), not dropped",
        )

    weights = _boltzmann_weights(conformer_energies, boltzmann_temperature)
    if weights is None:
        warn_once(
            logger,
            "boltzmann:degenerate",
            "conformer_weighting='boltzmann': energies are degenerate or "
            "unusable (T=%.3g K); using the uniform conformer draw",
            boltzmann_temperature,
        )
    return weights


def _weighted_conformer_order(
    ordered_best_first: list[PlacementSpec],
    weights: list[float],
    limit: int,
) -> list[PlacementSpec]:
    """Interleave *ordered_best_first* across conformers proportionally to *weights*.

    Largest-remainder (Hamilton) allocation applied at every prefix: pick the
    conformer with the largest deficit ``share_i * k - count_i`` at draw ``k``,
    ties going to the lower ``conformer_index``. Every prefix of the result is
    therefore an exact proportional apportionment (per-conformer error < 1 slot),
    and relative order *within* a conformer is preserved, so the existing prior +
    seeded tie-break still decides which spec of that conformer comes next.
    The step is RNG-free: same inputs, same output.

    Only the first *limit* specs are built; the caller never draws more than that
    from one bucket.
    """
    limit = min(limit, len(ordered_best_first))
    if limit <= 0:
        return []

    groups: dict[int, list[PlacementSpec]] = defaultdict(list)
    for spec in ordered_best_first:
        groups[int(spec.conformer_index)].append(spec)
    if len(groups) < 2:
        return ordered_best_first[:limit]

    keys = sorted(groups)
    total = sum(max(weights[key], 0.0) for key in keys)
    if total <= 0.0:
        return ordered_best_first[:limit]
    shares = {key: max(weights[key], 0.0) / total for key in keys}
    counts = dict.fromkeys(keys, 0)
    cursors = dict.fromkeys(keys, 0)

    out: list[PlacementSpec] = []
    while len(out) < limit:
        draw = len(out) + 1
        best_key: int | None = None
        best_deficit = 0.0
        for key in keys:
            if cursors[key] >= len(groups[key]):
                continue
            deficit = shares[key] * draw - counts[key]
            if best_key is None or deficit > best_deficit:
                best_key = key
                best_deficit = deficit
        if best_key is None:
            break
        out.append(groups[best_key][cursors[best_key]])
        cursors[best_key] += 1
        counts[best_key] += 1
    return out


# Site type, span rank, azimuth, face flip, binder, in-plane azimuth, conformer.
_AxisKey = str | tuple[int, int] | float | bool | tuple[bool, int] | int
# (spec, seeded rank, pose-axis key). Constant fields drop out of the robin.
_KeyedSpec = tuple[PlacementSpec, float, tuple[_AxisKey, ...]]


def _coprime_stride(n_keys: int) -> int:
    """Largest step at most ``n/2`` that still visits every key."""
    if n_keys <= 2:
        return 1
    step = n_keys // 2
    while math.gcd(step, n_keys) != 1:
        step -= 1
    return step


def _pose_axis_key(
    spec: PlacementSpec,
    *,
    cycle_conformer: bool,
    site_rank: Mapping[int, int],
) -> tuple[_AxisKey, ...]:
    """Pose axes in robin order. Site uses span rank; ``None`` binders sort last.

    Site type leads, then the spanned site, then azimuth. A count that holds
    both bridges and atops therefore alternates types before it repeats a
    site. Conformer is last, so a short draw does not spend its budget on
    extra conformers first. A bucket that is already one site type skips the
    constant type field and still opens on the next site.
    """
    en = spec.en_atom_index
    site_type = spec.site_type
    fields: tuple[_AxisKey, ...] = (
        str(site_type) if site_type is not None else "none",
        _site_axis_key(spec.site_index, site_rank),
        _grid_axis_key(spec.azimuth_deg),
        bool(spec.face_flip),
        (en is None, 0 if en is None else int(en)),
        _grid_axis_key(spec.azimuth_in_plane_deg),
    )
    if cycle_conformer:
        return (*fields, int(spec.conformer_index))
    return fields


def _phased_axis_order(
    rows: list[_KeyedSpec],
    phase: int,
    *,
    type_phase: int = 0,
    ligand_sites: frozenset[int] = frozenset(),
) -> list[PlacementSpec]:
    """Round-robin *rows* by key fields, opening each field on index *phase*.

    *type_phase* rotates only the outermost key. Occupancy counts use it so
    successive counts open on different site types. When *ligand_sites* is
    non-empty, site types with at least one substrate site are rotated ahead of
    ligand-only site types so opening contacts stay on open substrate sites.
    Nested site and azimuth keys stay on *phase*.
    """
    if not rows[0][2]:
        ordered = sorted(rows, key=lambda row: row[1])
        return [spec for spec, _rank, _key in ordered]

    groups: dict[_AxisKey, list[_KeyedSpec]] = defaultdict(list)
    for spec, rank, key in rows:
        groups[key[0]].append((spec, rank, key[1:]))
    if len(groups) < 2:
        return _phased_axis_order(
            next(iter(groups.values())),
            phase,
            ligand_sites=ligand_sites,
        )

    keys = sorted(groups)

    def _rotate(part: list[_AxisKey]) -> list[_AxisKey]:
        n_part = len(part)
        if n_part < 2:
            return part
        start_p = (phase + int(type_phase)) % n_part
        step_p = _coprime_stride(n_part)
        return [part[(start_p + off * step_p) % n_part] for off in range(n_part)]

    if ligand_sites:
        sub_keys = [
            k
            for k in keys
            if any(int(spec.site_index) not in ligand_sites for spec, _, _ in groups[k])
        ]
        sub_set = set(sub_keys)
        lig_keys = [k for k in keys if k not in sub_set]
        order = _rotate(sub_keys) + _rotate(lig_keys)
    else:
        order = _rotate(keys)
    # Once past the site level (first two key elements: site_type, site_rank),
    # every group shares a single site so ligand_sites partitioning is a no-op.
    next_ligand = ligand_sites if len(rows[0][2]) > 5 else frozenset()
    queues = [
        deque(_phased_axis_order(groups[key], phase, ligand_sites=next_ligand))
        for key in order
    ]
    return _drain_round_robin(queues)


def _diverse_shell_order(
    items: list[tuple[PlacementSpec, float]],
    *,
    phase: int,
    cycle_conformer: bool,
    site_rank: Mapping[int, int],
    type_phase: int = 0,
    ligand_sites: frozenset[int] = frozenset(),
) -> list[PlacementSpec]:
    """Milder tilts first; inside a tilt, phased pose-axis round-robin."""
    bands: dict[float, list[tuple[PlacementSpec, float]]] = defaultdict(list)
    for spec, rank in items:
        bands[_grid_axis_key(abs(float(spec.tilt_deg)))].append((spec, rank))
    ordered: list[PlacementSpec] = []
    for tilt_key in sorted(bands):
        rows = [
            (
                spec,
                rank,
                _pose_axis_key(
                    spec,
                    cycle_conformer=cycle_conformer,
                    site_rank=site_rank,
                ),
            )
            for spec, rank in bands[tilt_key]
        ]
        ordered.extend(
            _phased_axis_order(
                rows,
                phase,
                type_phase=type_phase,
                ligand_sites=ligand_sites,
            )
        )
    return ordered


def _round_robin_height_order(
    bucket: list[PlacementSpec],
    ranks: list[int],
    *,
    z_fraction_target: float,
    round_robin_sites: bool,
    site_rank: Mapping[int, int],
    cycle_conformer: bool = True,
    type_phase: int = 0,
    ligand_sites: frozenset[int] = frozenset(),
) -> list[PlacementSpec]:
    """Order *bucket* so successive draws cycle ``z_fraction`` shells.

    Within one shell, milder tilts come first. When *round_robin_sites* is
    True (porous void draws), shells open from *z_fraction_target* outward and
    round-robin sites in span order; otherwise each shell uses a phased
    pose-axis round-robin across site, azimuth, and conformer.
    """
    by_z: dict[float, list[tuple[PlacementSpec, float]]] = defaultdict(list)
    for spec, rank in zip(bucket, ranks, strict=True):
        by_z[_grid_axis_key(spec.z_fraction)].append((spec, float(rank)))
    z_keys = (
        sorted(by_z, key=lambda z: (abs(z - float(z_fraction_target)), z))
        if round_robin_sites
        else sorted(by_z)
    )
    columns: list[deque[PlacementSpec]] = []
    for phase, z_key in enumerate(z_keys):
        items = by_z[z_key]
        if round_robin_sites:
            by_site: dict[int, list[tuple[PlacementSpec, float]]] = defaultdict(list)
            for spec_i, rank_f in items:
                by_site[int(spec_i.site_index)].append((spec_i, rank_f))
            site_queues: list[deque[PlacementSpec]] = []
            for site_idx in sorted(
                by_site, key=lambda idx: _site_axis_key(idx, site_rank)
            ):
                ordered = sorted(
                    by_site[site_idx],
                    key=lambda item: _spec_prior_key(
                        item[0],
                        item[1],
                        z_fraction_target=z_fraction_target,
                    ),
                )
                site_queues.append(deque(spec_i for spec_i, _ in ordered))
            columns.append(deque(_drain_round_robin(site_queues)))
        else:
            columns.append(
                deque(
                    _diverse_shell_order(
                        items,
                        phase=phase,
                        cycle_conformer=cycle_conformer,
                        site_rank=site_rank,
                        type_phase=type_phase,
                        ligand_sites=ligand_sites,
                    )
                )
            )
    return _drain_round_robin(columns)


def _spec_site_bin(
    spec: PlacementSpec,
    site_bin_for_index: Callable[[int], str] | None,
) -> str:
    """Stratification bucket for *spec* (occupancy count or natural site type)."""
    if site_bin_for_index is not None:
        return str(site_bin_for_index(int(spec.site_index)))
    return str(spec.site_type) if spec.site_type is not None else "none"


def _stratified_sample(
    specs: list[PlacementSpec],
    n_desired: int,
    seed: int,
    *,
    preferred_site_types: tuple[str, ...] = (),
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
    round_robin_sites: bool = False,
    conformer_weights: list[float] | None = None,
    site_order: Sequence[int] | None = None,
    site_bin_for_index: Callable[[int], str] | None = None,
    ligand_sites: frozenset[int] = frozenset(),
    void_sites: frozenset[int] | None = None,
) -> list[PlacementSpec]:
    """Sample up to *n_desired* specs stratified by site bin (seeded, deterministic).

    Buckets default to ``site_type``. When *site_bin_for_index* is set, that
    key is used instead (an occupancy count under coverage) while each spec
    still carries its natural ``site_type``. Within each bucket, draws cycle
    ``z_fraction`` shells first so a short batch includes the contact, the
    halfway height, and the van der Waals standoff. Milder tilts still come
    first inside one shell, with a seeded tie-break so draws remain
    deterministic. When *preferred_site_types* is set (pores), those buckets
    are drawn first each round-robin pass. Occupancy counts are not preferred.
    When *round_robin_sites* is True, each shell
    round-robins *site_order* (numeric id if omitted). Otherwise each shell
    round-robins site, azimuth, and conformer from a phased diagonal. When
    *conformer_weights* is set, each bucket is additionally interleaved across
    ``conformer_index`` in proportion to those weights
    (:func:`_weighted_conformer_order`); that pass owns conformer order, and
    ``None`` leaves conformer in the shell round-robin.
    """
    if len(specs) <= 1 or n_desired <= 0:
        return list(specs[: max(0, n_desired)])
    limit = min(int(n_desired), len(specs))

    buckets: dict[str, list[PlacementSpec]] = defaultdict(list)
    for spec in specs:
        buckets[_spec_site_bin(spec, site_bin_for_index)].append(spec)

    weights = conformer_weights
    if weights is not None and not all(
        0 <= int(spec.conformer_index) < len(weights) for spec in specs
    ):
        warn_once(
            logger,
            "boltzmann:index-oor",
            "conformer weighting skipped: spec conformer_index out of range for "
            "%d weights; using the uniform conformer draw",
            len(weights),
        )
        weights = None

    preferred = [k for k in preferred_site_types if k in buckets]
    keys = preferred + [
        k for k in sorted(buckets, key=_bin_sort_key) if k not in preferred
    ]
    site_rank = _site_rank_map(site_order)
    rng = random.Random(seed)
    for bucket_index, key in enumerate(keys):
        bucket = buckets[key]
        ranks = list(range(len(bucket)))
        rng.shuffle(ranks)
        # Numeric bins are occupancy counts. Rotate the opening site type so
        # a draw of one pose per count is not the same binding mode nine times.
        type_phase = bucket_index if _is_count_bin(key) else 0
        # Porous void round-robin applies only to void buckets; wall buckets
        # keep the phased multi-site height order so successive heights span
        # distinct wall sites rather than repeating site 0.
        bucket_round_robin = round_robin_sites and (
            void_sites is None
            or (
                bool(bucket)
                and all(int(spec.site_index) in void_sites for spec in bucket)
            )
        )
        best_first = _round_robin_height_order(
            bucket,
            ranks,
            z_fraction_target=z_fraction_target,
            round_robin_sites=bucket_round_robin,
            site_rank=site_rank,
            cycle_conformer=weights is None,
            type_phase=type_phase,
            ligand_sites=ligand_sites,
        )

        if weights is not None:
            best_first = _weighted_conformer_order(best_first, weights, limit)
        # Pop from end → reverse so preferred (earlier) specs come off first.
        buckets[key] = list(reversed(best_first))

    selected: list[PlacementSpec] = []
    if not round_robin_sites and not any(_is_count_bin(str(k)) for k in keys):
        # On a bare surface catalog, visit every symmetry-unique site at least
        # once before revisiting an already-sampled site (e.g. cover both fcc
        # and hcp hollows on 4-site fcc(111)/hcp(0001) slabs when n_desired>=4).
        all_sites = {
            int(spec.site_index) for bucket in buckets.values() for spec in bucket
        }
        seen_sites: set[int] = set()
        while len(selected) < limit and len(seen_sites) < len(all_sites):
            progressed = False
            for key in keys:
                if len(selected) >= limit or len(seen_sites) >= len(all_sites):
                    break
                bucket = buckets[key]
                for idx in range(len(bucket) - 1, -1, -1):
                    site_idx = int(bucket[idx].site_index)
                    if site_idx not in seen_sites:
                        selected.append(bucket.pop(idx))
                        seen_sites.add(site_idx)
                        progressed = True
                        break
            if not progressed:
                break

    while len(selected) < limit:
        progressed = False
        for key in keys:
            if len(selected) >= limit:
                break
            bucket = buckets[key]
            if bucket:
                selected.append(bucket.pop())
                progressed = True
        if not progressed:
            break
    return selected


def _parallel_quota(n: int, parallel_fraction: float) -> int:
    if n <= 0:
        return 0
    return max(0, min(int(round(n * parallel_fraction)), n))


def build_batch_placement_specs(
    *,
    n_conformers: int,
    site_indices: list[int],
    site_type_for_index: Callable[[int], str | None],
    shape: str,
    n_binders: int,
    flat_aromatic: bool,
    parallel_fraction: float,
    n_desired: int,
    filter_spec: Callable[[PlacementSpec], bool] | None = None,
    dissociative: bool = False,
    n_hollow_pairs: int = 0,
    asymmetric_linear: bool = False,
    seed: int = _PLACEMENT_GRID_COUNT_SEED,
    preferred_site_types: tuple[str, ...] = (),
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
    round_robin_sites: bool = False,
    conformer_energies: list[float] | None = None,
    conformer_weighting: str = "uniform",
    boltzmann_temperature: float = DEFAULT_BOLTZMANN_TEMPERATURE_K,
    site_is_void_for_index: Callable[[int], bool] | None = None,
    site_bin_for_index: Callable[[int], str] | None = None,
    site_clearance_for_index: Callable[[int], float] | None = None,
    site_is_ligand_for_index: Callable[[int], bool] | None = None,
) -> list[PlacementSpec]:
    """BO candidate ``PlacementSpec`` list: full Cartesian grid (capped), then stratified subsample to *n_desired* (*seed*).

    Every shape uses the same height-shell stratified order. *site_bin_for_index*
    may remap sites into stratification buckets (an occupancy count under
    coverage) without changing the reported ``site_type``.

    With ``conformer_weighting="boltzmann"`` and *conformer_energies* supplied,
    the subsample allocates spec slots per ``conformer_index`` in proportion to
    ``exp(-(E_i - E_min) / (k_B * boltzmann_temperature))``. The allocation is
    deterministic (no RNG) and degrades to the uniform draw whenever the
    energies cannot support weighting. The dissociative branch pins
    ``conformer_index=0``, so it is never weighted.
    """
    n_desired = min(max(0, int(n_desired)), _MAX_MATERIALIZED_SPECS_CAP)
    if n_desired <= 0 or (not dissociative and int(n_conformers) <= 0):
        return []
    normalized_sites = site_indices if site_indices else [-1]
    conformer_weights = (
        None
        if dissociative
        else resolve_conformer_weights(
            n_conformers=n_conformers,
            conformer_energies=conformer_energies,
            conformer_weighting=conformer_weighting,
            boltzmann_temperature=boltzmann_temperature,
        )
    )
    base_fields = {
        "face_flip": False,
        "en_atom_index": None,
        "azimuth_in_plane_deg": 0.0,
    }

    def _fields(**overrides: Any) -> dict[str, Any]:
        return {**base_fields, **overrides}

    def _is_void_site(site_idx: int) -> bool:
        if site_is_void_for_index is not None:
            return bool(site_is_void_for_index(int(site_idx)))
        return site_type_for_index(int(site_idx)) == "pore"

    def _collect(
        items: Iterable[dict[str, Any]],
        cap: int,
    ) -> list[PlacementSpec]:
        """Collect specs from *items* until *cap*, applying filters when set."""
        out: list[PlacementSpec] = []
        for fields in items:
            if len(out) >= cap:
                break
            spec = PlacementSpec(
                **fields,
                site_type=site_type_for_index(int(fields["site_index"])),
                placement_index=0,
            )
            if filter_spec is None or filter_spec(spec):
                out.append(spec)
        return out

    ligand_site_set = (
        frozenset(
            int(site)
            for site in normalized_sites
            if site_is_ligand_for_index(int(site))
        )
        if site_is_ligand_for_index is not None
        else frozenset()
    )

    void_site_set = frozenset(
        int(site) for site in normalized_sites if _is_void_site(int(site))
    )

    def _subsample(
        specs: list[PlacementSpec],
        n: int,
        sub_seed: int,
        site_order: list[int],
    ) -> list[PlacementSpec]:
        return _stratified_sample(
            specs,
            n,
            sub_seed,
            preferred_site_types=preferred_site_types,
            z_fraction_target=z_fraction_target,
            round_robin_sites=round_robin_sites,
            conformer_weights=conformer_weights,
            site_order=site_order,
            site_bin_for_index=site_bin_for_index,
            ligand_sites=ligand_site_set,
            void_sites=void_site_set,
        )

    if dissociative:
        if n_hollow_pairs <= 0:
            specs = []
        else:
            # Shuffle pair indices before expanding z so early-cap is not
            # biased toward the first pairs in enumeration order.
            pair_indices = list(range(n_hollow_pairs))
            random.Random(seed).shuffle(pair_indices)
            items = (
                _fields(
                    conformer_index=0,
                    orientation_type="dissociative",
                    site_index=pair_idx,
                    tilt_deg=0.0,
                    azimuth_deg=0.0,
                    z_fraction=zfv,
                )
                for pair_idx, zfv in itertools.product(pair_indices, _WALL_Z_FRACTIONS)
            )
            working_cap = _working_set_cap(n_desired)
            specs = _collect(items, cap=working_cap)
            specs = _subsample(specs, n_desired, seed, pair_indices)
    else:
        site_list = list(normalized_sites)

        def _z_for_site(site_idx: int) -> tuple[float, ...]:
            return _kept_z_fractions(
                site_type_for_index(int(site_idx)),
                is_void=_is_void_site(site_idx),
            )

        site_z_pairs = _site_z_pairs(site_list, _z_for_site)

        def _pair_bin(site: int) -> str:
            if site_bin_for_index is not None:
                return str(site_bin_for_index(int(site)))
            site_type = site_type_for_index(int(site))
            return str(site_type) if site_type is not None else "none"

        pair_sites = [site for site, _z in site_z_pairs]
        pair_meta: dict[str, Any] = {
            "pair_bins": [_pair_bin(site) for site in pair_sites],
            "pair_sites": pair_sites,
            "pair_types": [
                str(site_type_for_index(int(site)) or "none") for site in pair_sites
            ],
            "pair_clearances": (
                None
                if site_clearance_for_index is None
                else [float(site_clearance_for_index(int(site))) for site in pair_sites]
            ),
            "pair_is_ligand": (
                None
                if site_is_ligand_for_index is None
                else [bool(site_is_ligand_for_index(int(site))) for site in pair_sites]
            ),
        }
        conformer_fastest = conformer_weights is not None
        best_ci = _best_conformer_index(conformer_weights)

        def _stream_flats(
            initial: Sequence[int], n_total: int, rng_extra: random.Random, cap: int
        ) -> Iterator[int]:
            seen_flats: set[int] = set()
            for flat in initial:
                val = int(flat)
                if val not in seen_flats:
                    seen_flats.add(val)
                    yield val
            if filter_spec is None or len(seen_flats) >= n_total:
                return
            dense_limit = max(int(cap) * _STREAM_DENSE_CAP_MULT, _STREAM_DENSE_MIN)
            if n_total <= dense_limit:
                remaining = [idx for idx in range(n_total) if idx not in seen_flats]
                rng_extra.shuffle(remaining)
                yield from remaining
                return
            budget = min(
                n_total - len(seen_flats),
                max(int(cap) * _STREAM_RANDOM_CAP_MULT, _STREAM_RANDOM_MIN),
            )
            draws = 0
            max_draws = budget * _STREAM_RANDOM_MAX_DRAW_FACTOR
            while len(seen_flats) < n_total and budget > 0 and draws < max_draws:
                draws += 1
                cand = rng_extra.randrange(n_total)
                if cand not in seen_flats:
                    seen_flats.add(cand)
                    budget -= 1
                    yield cand

        if site_clearance_for_index is not None or site_is_ligand_for_index is not None:

            def _site_priority_key(item: tuple[int, int]) -> tuple[int, float, int]:
                pos_i, site = item
                is_lig = (
                    bool(site_is_ligand_for_index(int(site)))
                    if site_is_ligand_for_index is not None
                    else False
                )
                clr = (
                    float(site_clearance_for_index(int(site)))
                    if site_clearance_for_index is not None
                    else 0.0
                )
                return _bundle_sort_key((is_lig, clr, [pos_i]))

            subsample_site_order = [
                site for _, site in sorted(enumerate(site_list), key=_site_priority_key)
            ]
        else:
            subsample_site_order = site_list

        def _build_cartesian_pool(
            *,
            orient: str,
            tilts: tuple[float, ...],
            azimuths: tuple[float, ...],
            face_flips: tuple[bool, ...],
            n_bind: int,
            pool_seed: int,
            cap: int,
        ) -> list[PlacementSpec]:
            n_pairs = len(site_z_pairs)
            n_ff = len(face_flips)
            n_tilt = len(tilts)
            n_az = len(azimuths)
            n_leading = n_conformers * n_bind * n_ff * n_tilt * n_az
            n_total = n_leading * n_pairs
            pool_rng = random.Random(pool_seed)
            flat_indices = _weighted_or_round_robin_flats(
                leading_size=n_leading,
                n_pairs=n_pairs,
                n_conformers=n_conformers,
                conformer_fastest=conformer_fastest,
                cap=cap,
                rng=pool_rng,
                best_conformer_index=best_ci,
                conformer_weights=conformer_weights,
                **pair_meta,
            )
            # Under weighting, conformer varies fastest so a full walk is not
            # conformer 0 first.
            shape_axes = (
                (n_bind, n_ff, n_tilt, n_az, n_pairs, n_conformers)
                if conformer_fastest
                else (n_conformers, n_bind, n_ff, n_tilt, n_az, n_pairs)
            )

            def _items():
                for flat in _stream_flats(flat_indices, n_total, pool_rng, cap):
                    coords = _unravel_product_index(flat, shape_axes)
                    if conformer_fastest:
                        ei, ff_i, tl_i, az_i, pair_i, ci = coords
                    else:
                        ci, ei, ff_i, tl_i, az_i, pair_i = coords
                    site, z_fraction = site_z_pairs[pair_i]
                    yield _fields(
                        conformer_index=ci,
                        orientation_type=orient,
                        face_flip=face_flips[ff_i],
                        en_atom_index=ei if n_bind > 1 else None,
                        site_index=site,
                        tilt_deg=tilts[tl_i],
                        azimuth_deg=azimuths[az_i],
                        z_fraction=z_fraction,
                    )

            return _collect(_items(), cap=cap)

        if flat_aromatic:
            n_par = _parallel_quota(n_desired, parallel_fraction)
            n_en = n_desired - n_par

            n_pairs = len(site_z_pairs)
            n_par_total = _flat_aromatic_parallel_total(
                n_conformers=n_conformers, n_site_z=n_pairs
            )
            n_bind = max(n_binders, 1)
            shared_cap = _working_set_cap(n_desired)

            def _build_par_pool() -> list[PlacementSpec]:
                par_rng = random.Random(seed)
                n_aips = _parallel_tilt_aip_counts()
                if conformer_fastest and conformer_weights is not None:
                    n_az_p = len(_AZIMUTH)
                    per_tilt_single = [n_az_p * n_pairs * na for na in n_aips]
                    block_tilt_sum_single = sum(per_tilt_single)

                    def _par_single_to_flat(single_idx: int, ci: int) -> int:
                        ff_i, rem = divmod(single_idx, block_tilt_sum_single)
                        offset = ff_i * block_tilt_sum_single * n_conformers
                        for chunk_s, na in zip(per_tilt_single, n_aips, strict=True):
                            if rem < chunk_s:
                                az_pair, aip_i = divmod(rem, na)
                                return (
                                    offset + (az_pair * n_conformers + ci) * na + aip_i
                                )
                            rem -= chunk_s
                            offset += chunk_s * n_conformers
                        return offset

                    par_flats = _weighted_conformer_working_set_flats(
                        n_par_total,
                        n_conformers,
                        shared_cap,
                        par_rng,
                        conformer_weights,
                        flat_from_single=_par_single_to_flat,
                    )
                else:
                    par_flats = _working_set_flat_indices(
                        n_par_total, shared_cap, par_rng
                    )
                par_pair_stride = (
                    int(n_aips[0])
                    if not conformer_fastest
                    else (int(n_conformers) * int(n_aips[0]))
                )
                par_flats = _ensure_bin_pair_flats(
                    par_flats,
                    n_pairs=n_pairs,
                    pair_axis_stride=par_pair_stride,
                    cap=shared_cap,
                    rng=par_rng,
                    forced_offset=best_ci * int(n_aips[0]) if conformer_fastest else 0,
                    **pair_meta,
                )

                def _par_items():
                    for flat in _stream_flats(
                        par_flats, n_par_total, par_rng, shared_cap
                    ):
                        ci, ff, tl, azv, zfv, aip, si = _unravel_parallel_flat(
                            flat,
                            n_conformers=n_conformers,
                            site_z_pairs=site_z_pairs,
                            conformer_fastest=conformer_fastest,
                        )
                        yield _fields(
                            conformer_index=ci,
                            orientation_type="parallel",
                            face_flip=ff,
                            site_index=si,
                            tilt_deg=tl,
                            azimuth_deg=azv,
                            azimuth_in_plane_deg=aip,
                            z_fraction=zfv,
                        )

                return _collect(_par_items(), cap=shared_cap)

            en_seed = seed + _POLICY_BRANCH_SEED_STEP

            def _build_en_pool() -> list[PlacementSpec]:
                return _build_cartesian_pool(
                    orient="EN-down",
                    tilts=_TILT_FULL,
                    azimuths=_AZIMUTH,
                    face_flips=(False,),
                    n_bind=n_bind,
                    pool_seed=en_seed,
                    cap=shared_cap,
                )

            # Build a 0-quota branch lazily only if the active branch falls short.
            par_pool: list[PlacementSpec] | None = (
                _build_par_pool() if n_par > 0 else None
            )
            en_pool: list[PlacementSpec] | None = _build_en_pool() if n_en > 0 else None
            n_par_take = min(n_par, len(par_pool)) if par_pool is not None else 0
            n_en_take = min(n_en, len(en_pool)) if en_pool is not None else 0
            deficit = n_desired - (n_par_take + n_en_take)
            if deficit > 0:
                if par_pool is None:
                    par_pool = _build_par_pool()
                par_extra = min(deficit, len(par_pool) - n_par_take)
                n_par_take += par_extra
                deficit -= par_extra
                if deficit > 0:
                    if en_pool is None:
                        en_pool = _build_en_pool()
                    n_en_take += min(deficit, len(en_pool) - n_en_take)

            par_specs = (
                _subsample(par_pool, n_par_take, seed, subsample_site_order)
                if n_par_take > 0 and par_pool is not None
                else []
            )
            en_specs = (
                _subsample(en_pool, n_en_take, en_seed, subsample_site_order)
                if n_en_take > 0 and en_pool is not None
                else []
            )
            specs = par_specs + en_specs
        else:
            orient = "vertical" if shape == "linear" else "round"
            tilts = (0.0,) if shape == "atomic" else _TILT_FULL
            azimuths = (0.0,) if shape == "atomic" else _AZIMUTH
            face_flips = (
                (False, True) if (shape == "linear" and asymmetric_linear) else (False,)
            )
            n_bind = 1 if shape in ("atomic", "linear") else max(n_binders, 1)
            n_total = (
                n_conformers
                * n_bind
                * len(face_flips)
                * len(tilts)
                * len(azimuths)
                * len(site_z_pairs)
            )
            working_cap = _working_set_cap(n_desired, n_total)
            pool = _build_cartesian_pool(
                orient=orient,
                tilts=tilts,
                azimuths=azimuths,
                face_flips=face_flips,
                n_bind=n_bind,
                pool_seed=seed,
                cap=working_cap,
            )
            specs = _subsample(pool, n_desired, seed, subsample_site_order)

    for i, spec in enumerate(specs):
        spec.placement_index = i

    return specs[:n_desired]
