"""Sampler policy for batch-based BO placement spec proposals."""

import itertools
import logging
import math
import random
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from .._logging import warn_once
from .._numeric_defaults import DEFAULT_BOLTZMANN_TEMPERATURE_K, K_B_EV_PER_K
from ..models import OrientationType, PlacementSpec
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


def _is_count_bin(key: str) -> bool:
    """Return True when *key* is a non-negative integer occupancy count label."""
    return str(key).isdigit()


def _clearances_tie(left: float, right: float) -> bool:
    """Whether two non-NaN clearances tie within site-neighbor tolerance."""
    if (left >= 0.0) != (right >= 0.0):
        return False
    return left == right or abs(left - right) <= float(_SITE_NEIGHBOR_ABS_TOL_ANGSTROM)


def _best_conformer_index(conformer_weights: Sequence[float] | None) -> int:
    """Index of the highest-weight conformer, or 0 when unweighted."""
    if not conformer_weights:
        return 0
    return max(range(len(conformer_weights)), key=lambda i: conformer_weights[i])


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


def _working_set_cap(n_desired: int) -> int:
    """Seeded working-set size capped by ``_GRID_BUILD_CAP``."""
    desired = min(max(0, int(n_desired)), _MAX_MATERIALIZED_SPECS_CAP)
    return min(
        _GRID_BUILD_CAP,
        desired * _EARLY_CAP_WORKING_SET_MULTIPLIER,
    )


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


@dataclass(frozen=True, slots=True)
class _PairMeta:
    """Per-``(site, z)`` pair metadata shared across working-set builders."""

    bins: Sequence[str]
    sites: Sequence[int]
    types: Sequence[str]
    clearances: Sequence[float] | None = None
    is_ligand: Sequence[bool] | None = None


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
    queues: list[deque[int]] = []
    for pair in pair_order:
        draws = [
            rng.randrange(i * n_lead // per_pair, (i + 1) * n_lead // per_pair)
            for i in range(per_pair)
        ]
        rng.shuffle(draws)
        queues.append(
            deque(int(lead) * int(n_pairs) + int(pair) for lead in reversed(draws))
        )
    return _drain_round_robin(queues, limit=cap)


def _open_nonnegative(value: float) -> bool:
    """Return whether *value* is a non-overlapping clearance (finite or ``+inf``)."""
    return (not math.isnan(value)) and float(value) >= 0.0


def _bundle_sort_key(item: tuple[bool, float, list[int]]) -> tuple[int, float, int]:
    """Open substrate sites first (``+inf`` clearest), then ligands, then overlaps."""
    is_ligand, clearance, pairs = item
    tier = 1 if is_ligand else (0 if _open_nonnegative(clearance) else 2)
    score = float("inf") if math.isnan(clearance) else -float(clearance)
    return (tier, score, int(pairs[0]))


def _occupancy_type_bundles(
    meta: _PairMeta,
) -> tuple[dict[str, dict[str, list[tuple[bool, float, list[int]]]]], list[str]] | None:
    """Group height pairs by occupancy count and site type (None if non-occupancy)."""
    if not meta.bins or not all(_is_count_bin(key) for key in meta.bins):
        return None
    raw: dict[tuple[str, str], list[tuple[bool, float, list[int]]]] = defaultdict(list)
    for (_site, count, site_type), group in itertools.groupby(
        range(len(meta.bins)),
        key=lambda p: (meta.sites[p], meta.bins[p], meta.types[p]),
    ):
        pairs = list(group)
        first = pairs[0]
        is_lig = bool(meta.is_ligand[first]) if meta.is_ligand is not None else False
        clearance = (
            float(meta.clearances[first]) if meta.clearances is not None else 0.0
        )
        raw[(count, site_type)].append((is_lig, clearance, pairs))

    by_count: dict[str, dict[str, list[tuple[bool, float, list[int]]]]] = {}
    for count, site_type in sorted(
        raw, key=lambda item: (_bin_sort_key(item[0]), item[1])
    ):
        by_count.setdefault(count, {})[site_type] = sorted(
            raw[(count, site_type)], key=_bundle_sort_key
        )
    return by_count, list(by_count)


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
    """Select one open substrate contact bundle per occupancy count, rotating site type."""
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


def _occupancy_contact_waves(
    meta: _PairMeta,
    *,
    include_ties: bool = False,
) -> (
    tuple[
        dict[str, dict[str, list[tuple[bool, float, list[int]]]]],
        list[str],
        list[tuple[str, float, list[int]]],
        list[int],
    ]
    | None
):
    """Build grouped bundles, count winners, and ordered opening contact pairs."""
    grouped = _occupancy_type_bundles(meta)
    if grouped is None:
        return None
    by_count, counts_order = grouped
    winners = _count_contact_representatives(by_count, counts_order)
    contact_pairs = [int(pairs[0]) for _count, _clearance, pairs in winners]
    if include_ties:
        tie_queues: list[deque[list[int]]] = []
        for count, clearance, pairs in winners:
            winner_pair = pairs[0]
            typed_ties: list[deque[list[int]]] = []
            for site_type in sorted(by_count[count]):
                ties = deque(
                    entry_pairs
                    for entry_is_lig, entry_clear, entry_pairs in by_count[count][
                        site_type
                    ]
                    if not entry_is_lig
                    and entry_pairs[0] != winner_pair
                    and _clearances_tie(entry_clear, clearance)
                )
                if ties:
                    typed_ties.append(ties)
            tie_queues.append(deque(_drain_round_robin(typed_ties)))
        contact_pairs.extend(
            int(bundle[0]) for bundle in _drain_round_robin(tie_queues)
        )
    contact_pairs.extend(
        _drain_round_robin(
            _other_type_contact_columns(by_count, winners, set(contact_pairs))
        )
    )
    return by_count, counts_order, winners, contact_pairs


def _bundle_flat_stream(
    pairs: Sequence[int],
    n_lead: int,
    n_last: int,
    emitted_o0: set[int],
) -> Iterator[int]:
    """Yield flat indices for a bundle across orientations, skipping *emitted_o0*."""
    for orient in range(n_lead):
        base = orient * n_last
        for pair in pairs:
            if orient > 0 or pair not in emitted_o0:
                yield base + pair


def _working_set_pair_round_robin(
    leading_size: int,
    n_pairs: int,
    meta: _PairMeta,
    cap: int,
    rng: random.Random,
) -> list[int]:
    """Return capped flats prioritizing one contact per occupancy count and site type."""
    n_last = int(n_pairs)
    n_lead = int(leading_size)
    n_total = n_lead * n_last
    if n_total <= 0 or cap <= 0:
        return []
    if cap >= n_total:
        return list(range(n_total))
    waves = _occupancy_contact_waves(meta, include_ties=True)
    if waves is None:
        return _spread_pair_orientation_flats(n_lead, n_last, meta.bins, cap, rng)
    by_count, counts_order, winners, contact_pairs = waves

    opening = itertools.chain(
        contact_pairs,
        *(pairs[1:] for _count, _clearance, pairs in winners),
    )
    flats = list(dict.fromkeys(opening))[:cap]
    if len(flats) >= cap:
        return flats
    emitted_o0 = set(flats)

    all_bundles = itertools.chain.from_iterable(
        by_count[count][site_type]
        for count in counts_order
        for site_type in sorted(by_count[count])
    )
    streams: deque[Iterator[int]] = deque(
        _bundle_flat_stream(pairs, n_lead, n_last, emitted_o0)
        for _is_lig, _clearance, pairs in all_bundles
    )
    while len(flats) < cap and streams:
        stream = streams.popleft()
        nxt = next(stream, None)
        if nxt is not None:
            flats.append(nxt)
            streams.append(stream)
    return flats


def _ensure_bin_pair_flats(
    flats: Sequence[int],
    *,
    meta: _PairMeta,
    n_pairs: int,
    pair_axis_stride: int,
    cap: int,
    rng: random.Random,
    forced_offset: int = 0,
) -> list[int]:
    """Prepend contact flats so every count and site type survives *cap*."""
    if cap <= 0 or n_pairs <= 0:
        return []
    waves = _occupancy_contact_waves(meta, include_ties=False)
    if waves is None:
        forced_pairs = [
            int(queue[0])
            for queue in _bin_pair_queues(int(n_pairs), meta.bins, rng)
            if queue
        ]
    else:
        _by_count, _counts_order, _winners, forced_pairs = waves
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
        added = 0
        next_active: list[int] = []
        for i in active:
            take = min(max_per_conformer - counts[i], int(remaining * pos_w[i] / w_sum))
            counts[i] += take
            added += take
            if counts[i] < max_per_conformer:
                next_active.append(i)
        remaining -= added
        active = next_active
        if added == 0:
            active.sort(
                key=lambda i: (
                    -(remaining * pos_w[i] / w_sum - int(remaining * pos_w[i] / w_sum)),
                    -pos_w[i],
                    i,
                )
            )
            chosen = active[:remaining]
            for i in chosen:
                counts[i] += 1
            remaining -= len(chosen)
            break
    if remaining > 0:
        fallback = [i for i in range(n_conf) if counts[i] < max_per_conformer]
        while remaining > 0 and fallback:
            q, r = divmod(remaining, len(fallback))
            next_fallback: list[int] = []
            for pos, i in enumerate(fallback):
                want = q + (1 if pos < r else 0)
                take = min(max_per_conformer - counts[i], want)
                counts[i] += take
                remaining -= take
                if counts[i] < max_per_conformer:
                    next_fallback.append(i)
            fallback = next_fallback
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
    cap: int,
    rng: random.Random,
    meta: _PairMeta,
    best_conformer_index: int = 0,
    conformer_weights: Sequence[float] | None = None,
) -> list[int]:
    """Build working-set flats for conformer-weighted or unweighted branches."""
    if conformer_weights is not None:
        n_total = int(leading_size) * int(n_pairs)
        flats = _weighted_conformer_working_set_flats(
            n_total, n_conformers, cap, rng, conformer_weights
        )
        return _ensure_bin_pair_flats(
            flats,
            meta=meta,
            n_pairs=n_pairs,
            pair_axis_stride=n_conformers,
            cap=cap,
            rng=rng,
            forced_offset=best_conformer_index,
        )
    return _working_set_pair_round_robin(leading_size, n_pairs, meta, cap, rng)


def _drain_round_robin[T](
    queues: Sequence[deque[T]],
    *,
    limit: int | None = None,
) -> list[T]:
    """Pop one item from each non-empty queue until empty or *limit* reached."""
    drained: list[T] = []
    while limit is None or len(drained) < limit:
        progressed = False
        for queue in queues:
            if queue:
                drained.append(queue.popleft())
                progressed = True
                if limit is not None and len(drained) >= limit:
                    return drained
        if not progressed:
            break
    return drained


def _parallel_aip_values(tilt: float) -> tuple[float, ...]:
    """Return in-plane azimuth values at *tilt* (collapsing to ``(0.0,)`` at tilt 0)."""
    return (0.0,) if float(tilt) == 0.0 else _AZIMUTH_IN_PLANE


_PARALLEL_TILT_AIP_COUNTS: tuple[int, ...] = tuple(
    len(_parallel_aip_values(tl)) for tl in _TILT_PARALLEL
)
_PARALLEL_TILT_AIP_SUM: int = sum(_PARALLEL_TILT_AIP_COUNTS)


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
    return n_conformers * 2 * len(_AZIMUTH) * int(n_site_z) * _PARALLEL_TILT_AIP_SUM


def _unravel_parallel_flat(
    flat: int,
    *,
    n_conformers: int,
    site_z_pairs: Sequence[tuple[int, float]],
    conformer_fastest: bool,
) -> tuple[int, bool, float, float, float, float, int]:
    """Decode parallel flat index to ``(ci, ff, tilt, az, zf, aip, site)``."""
    n_az = len(_AZIMUTH)
    n_pairs = len(site_z_pairs)
    n_ff = 2
    az_pairs = n_az * n_pairs
    block_tilt_sum = az_pairs * _PARALLEL_TILT_AIP_SUM
    rem = int(flat)
    c_mult = n_conformers if conformer_fastest else 1
    if not conformer_fastest:
        ci, rem = divmod(rem, n_ff * block_tilt_sum)
    ff_i, rem = divmod(rem, block_tilt_sum * c_mult)
    tilt_stride = az_pairs * c_mult
    for i, na_i in enumerate(_PARALLEL_TILT_AIP_COUNTS):
        chunk = tilt_stride * na_i
        if rem < chunk:
            tl_i = i
            break
        rem -= chunk
    else:
        raise AssertionError("unreachable")  # pragma: no cover
    na = _PARALLEL_TILT_AIP_COUNTS[tl_i]
    az_i, rem = divmod(rem, n_pairs * c_mult * na)
    pair_i, rem = divmod(rem, c_mult * na)
    if conformer_fastest:
        ci, aip_i = divmod(rem, na)
    else:
        aip_i = rem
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


def _parallel_single_to_flat(
    single_idx: int,
    ci: int,
    *,
    n_conformers: int,
    n_pairs: int,
) -> int:
    """Encode single-conformer parallel index and conformer id into a flat index."""
    az_pairs = len(_AZIMUTH) * n_pairs
    block_tilt_sum_single = az_pairs * _PARALLEL_TILT_AIP_SUM
    ff_i, rem = divmod(single_idx, block_tilt_sum_single)
    offset = ff_i * block_tilt_sum_single * n_conformers
    for na in _PARALLEL_TILT_AIP_COUNTS:
        chunk_s = az_pairs * na
        if rem < chunk_s:
            az_pair, aip_i = divmod(rem, na)
            return offset + (az_pair * n_conformers + ci) * na + aip_i
        rem -= chunk_s
        offset += chunk_s * n_conformers
    raise AssertionError("unreachable")  # pragma: no cover


def _standard_grid_axes(
    shape: str,
    n_binders: int,
    *,
    asymmetric_linear: bool,
) -> tuple[
    OrientationType, tuple[float, ...], tuple[float, ...], tuple[bool, ...], int
]:
    """Return ``(orient, tilts, azimuths, face_flips, n_bind)`` for non-aromatic shapes."""
    if shape == "atomic":
        return ("round", (0.0,), (0.0,), (False,), 1)
    if shape == "linear":
        return (
            "vertical",
            _TILT_FULL,
            _AZIMUTH,
            (False, True) if asymmetric_linear else (False,),
            1,
        )
    return ("round", _TILT_FULL, _AZIMUTH, (False,), max(n_binders, 1))


def max_batch_placement_specs(
    *,
    n_conformers: int,
    site_indices: list[int],
    n_binders: int,
    flat_aromatic: bool,
    dissociative: bool = False,
    n_hollow_pairs: int = 0,
    dissociative_pair_indices: Sequence[int] | None = None,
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
    if dissociative:
        n_pairs = (
            len(dissociative_pair_indices)
            if dissociative_pair_indices is not None
            else int(n_hollow_pairs)
        )
        if n_pairs <= 0:
            return 0
        return min(n_pairs * len(_WALL_Z_FRACTIONS), _GRID_BUILD_CAP)
    if int(n_conformers) <= 0:
        return 0

    z_total = _kept_z_total(
        site_indices,
        site_type_for_index,
        site_is_void_for_index=site_is_void_for_index,
    )

    if flat_aromatic:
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
        return min(parallel, _GRID_BUILD_CAP) + min(en_down, _GRID_BUILD_CAP)

    _orient, tilts, azimuths, face_flips, n_bind = _standard_grid_axes(
        shape, n_binders, asymmetric_linear=asymmetric_linear
    )
    return min(
        n_conformers * n_bind * len(face_flips) * len(tilts) * len(azimuths) * z_total,
        _GRID_BUILD_CAP,
    )


def _spec_prior_key(
    spec: PlacementSpec,
    tie: float,
    *,
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
) -> tuple[float, float]:
    """Return soft physical prior sort key (milder tilt and target ``z_fraction`` first)."""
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
    """Compute deterministic Boltzmann weights, or ``None`` when uniform fallback applies."""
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
    """Interleave *ordered_best_first* across conformers proportionally to *weights*."""
    limit = min(limit, len(ordered_best_first))
    if limit <= 0:
        return []

    groups: dict[int, list[PlacementSpec]] = defaultdict(list)
    for spec in ordered_best_first:
        groups[int(spec.conformer_index)].append(spec)
    if len(groups) < 2:
        return ordered_best_first[:limit]

    keys = sorted(groups)
    pos_keys = [key for key in keys if weights[key] > 0.0]
    if not pos_keys:
        return ordered_best_first[:limit]
    zero_keys = [key for key in keys if weights[key] <= 0.0]
    cursors = dict.fromkeys(keys, 0)
    active = list(pos_keys)
    credit = dict.fromkeys(pos_keys, 0.0)

    out: list[PlacementSpec] = []
    while len(out) < limit and active:
        active_total = sum(weights[key] for key in active)
        for key in active:
            credit[key] += weights[key] / active_total
        best_key = max(active, key=lambda key: credit[key])
        credit[best_key] -= 1.0
        out.append(groups[best_key][cursors[best_key]])
        cursors[best_key] += 1
        if cursors[best_key] >= len(groups[best_key]):
            active.remove(best_key)
    while len(out) < limit and zero_keys:
        progressed = False
        for key in zero_keys:
            if len(out) >= limit:
                break
            if cursors[key] < len(groups[key]):
                out.append(groups[key][cursors[key]])
                cursors[key] += 1
                progressed = True
        if not progressed:
            break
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
    """Build pose-axis tuple in round-robin priority order (site type, site, azimuth, ..., conformer)."""
    en = spec.en_atom_index
    site_type = spec.site_type
    fields: tuple[_AxisKey, ...] = (
        str(site_type) if site_type is not None else "none",
        _site_axis_key(spec.site_index, site_rank),
        _round_grid_float(spec.azimuth_deg),
        bool(spec.face_flip),
        (en is None, 0 if en is None else int(en)),
        _round_grid_float(spec.azimuth_in_plane_deg),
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
    depth: int = 0,
) -> list[PlacementSpec]:
    """Round-robin *rows* across key axes, opening each axis on *phase* (substrate before ligand)."""
    if not rows[0][2]:
        ordered = sorted(rows, key=lambda row: row[1])
        return [spec for spec, _rank, _key in ordered]

    groups: dict[_AxisKey, list[_KeyedSpec]] = defaultdict(list)
    for spec, rank, key in rows:
        groups[key[0]].append((spec, rank, key[1:]))
    next_ligand = ligand_sites if depth == 0 else frozenset()
    if len(groups) < 2:
        return _phased_axis_order(
            next(iter(groups.values())),
            phase,
            ligand_sites=next_ligand,
            depth=depth + 1,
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
    queues = [
        deque(
            _phased_axis_order(
                groups[key], phase, ligand_sites=next_ligand, depth=depth + 1
            )
        )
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
        bands[_round_grid_float(abs(float(spec.tilt_deg)))].append((spec, rank))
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
    round_robin_sites: bool,
    site_rank: Mapping[int, int],
    cycle_conformer: bool = True,
    type_phase: int = 0,
    ligand_sites: frozenset[int] = frozenset(),
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
) -> list[PlacementSpec]:
    """Order *bucket* cycling ``z_fraction`` shells first, then milder tilts and pose diversity."""
    by_z: dict[float, list[tuple[PlacementSpec, float]]] = defaultdict(list)
    for spec, rank in zip(bucket, ranks, strict=True):
        by_z[_round_grid_float(spec.z_fraction)].append((spec, float(rank)))
    z_target = float(z_fraction_target)
    z_keys = sorted(by_z, key=lambda z: (abs(z - z_target), z))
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
                        item[0], item[1], z_fraction_target=z_target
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


def _site_bin_label(
    site_index: int,
    site_type: str | None,
    site_bin_for_index: Callable[[int], str] | None,
) -> str:
    """Stratification bucket for a site (occupancy count or natural site type)."""
    if site_bin_for_index is not None:
        return str(site_bin_for_index(int(site_index)))
    return str(site_type) if site_type is not None else "none"


def _select_unique_site_prefix(
    buckets: dict[str, list[PlacementSpec]],
    keys: Sequence[str],
    limit: int,
) -> list[PlacementSpec]:
    """Visit each unique site once in forward bucket order, mutating *buckets* in place."""
    all_sites = {int(spec.site_index) for bucket in buckets.values() for spec in bucket}
    target = min(limit, len(all_sites))
    selected: list[PlacementSpec] = []
    seen_sites: set[int] = set()
    popped: dict[str, set[int]] = {key: set() for key in keys}
    cursors: dict[str, int] = dict.fromkeys(keys, 0)
    while len(selected) < target:
        progressed = False
        for key in keys:
            if len(selected) >= target:
                break
            bucket = buckets[key]
            idx = cursors[key]
            while idx < len(bucket) and int(bucket[idx].site_index) in seen_sites:
                idx += 1
            if idx < len(bucket):
                selected.append(bucket[idx])
                popped[key].add(idx)
                seen_sites.add(int(bucket[idx].site_index))
                cursors[key] = idx + 1
                progressed = True
            else:
                cursors[key] = idx
        if not progressed:
            break
    for key, removed in popped.items():
        if removed:
            buckets[key] = [
                spec for idx, spec in enumerate(buckets[key]) if idx not in removed
            ]
    return selected


def _validated_conformer_weights(
    specs: Sequence[PlacementSpec],
    weights: list[float] | None,
) -> list[float] | None:
    """Return *weights* if every spec's conformer index is in range, else ``None``."""
    if weights is None:
        return None
    if all(0 <= int(spec.conformer_index) < len(weights) for spec in specs):
        return weights
    warn_once(
        logger,
        "boltzmann:index-oor",
        "conformer weighting skipped: spec conformer_index out of range for "
        "%d weights; using the uniform conformer draw",
        len(weights),
    )
    return None


def _is_void_bucket(
    bucket: Sequence[PlacementSpec], void_sites: frozenset[int] | None
) -> bool:
    """Return whether *bucket* qualifies for porous void round-robin ordering."""
    return void_sites is None or all(int(s.site_index) in void_sites for s in bucket)


def _stratified_sample(
    specs: list[PlacementSpec],
    n_desired: int,
    seed: int,
    *,
    preferred_site_types: tuple[str, ...] = (),
    round_robin_sites: bool = False,
    conformer_weights: list[float] | None = None,
    site_order: Sequence[int] | None = None,
    site_bin_for_index: Callable[[int], str] | None = None,
    ligand_sites: frozenset[int] = frozenset(),
    void_sites: frozenset[int] | None = None,
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
) -> list[PlacementSpec]:
    """Sample up to *n_desired* specs deterministically, stratified by site bin and height shell."""
    if len(specs) <= 1 or n_desired <= 0:
        return list(specs[: max(0, n_desired)])
    limit = min(int(n_desired), len(specs))

    buckets: dict[str, list[PlacementSpec]] = defaultdict(list)
    for spec in specs:
        buckets[
            _site_bin_label(spec.site_index, spec.site_type, site_bin_for_index)
        ].append(spec)

    weights = _validated_conformer_weights(specs, conformer_weights)
    keys = list(
        dict.fromkeys(
            [
                *(k for k in preferred_site_types if k in buckets),
                *sorted(buckets, key=_bin_sort_key),
            ]
        )
    )
    site_rank = {int(s): i for i, s in enumerate(dict.fromkeys(site_order or ()))}
    rng = random.Random(seed)
    has_count_bins = False
    for bucket_index, key in enumerate(keys):
        bucket = buckets[key]
        ranks = list(range(len(bucket)))
        rng.shuffle(ranks)
        # Numeric bins are occupancy counts. Rotate the opening site type so
        # a draw of one pose per count is not the same binding mode nine times.
        is_count = _is_count_bin(key)
        has_count_bins |= is_count
        # Porous void round-robin applies only to void buckets; wall buckets
        # keep the phased multi-site height order so successive heights span
        # distinct wall sites rather than repeating site 0.
        best_first = _round_robin_height_order(
            bucket,
            ranks,
            round_robin_sites=round_robin_sites and _is_void_bucket(bucket, void_sites),
            site_rank=site_rank,
            cycle_conformer=weights is None,
            type_phase=bucket_index if is_count else 0,
            ligand_sites=ligand_sites,
            z_fraction_target=z_fraction_target,
        )
        if weights is not None:
            best_first = _weighted_conformer_order(best_first, weights, limit)
        buckets[key] = best_first

    # On a bare surface catalog, visit every symmetry-unique site at least
    # once before revisiting an already-sampled site (e.g. cover both fcc
    # and hcp hollows on 4-site fcc(111)/hcp(0001) slabs when n_desired>=4).
    selected = (
        _select_unique_site_prefix(buckets, keys, limit)
        if not round_robin_sites and not has_count_bins
        else []
    )
    return selected + _drain_round_robin(
        [deque(buckets[key]) for key in keys], limit=limit - len(selected)
    )


def _stream_flats(
    initial: Sequence[int],
    n_total: int,
    rng_extra: random.Random,
    cap: int,
    *,
    has_filter: bool,
) -> Iterator[int]:
    """Yield unique flat indices from *initial*, backfilling when filtered."""
    seen_flats: set[int] = set()
    for flat in initial:
        val = int(flat)
        if val not in seen_flats:
            seen_flats.add(val)
            yield val
    if not has_filter or len(seen_flats) >= n_total:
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


@dataclass(frozen=True, slots=True)
class _BatchGrid:
    """Shared site-grid inputs for non-dissociative spec pool builders."""

    n_conformers: int
    site_z_pairs: Sequence[tuple[int, float]]
    pair_meta: _PairMeta
    site_order: Sequence[int]
    ligand_sites: frozenset[int]
    void_sites: frozenset[int]
    site_type_for_index: Callable[[int], str | None]
    site_bin_for_index: Callable[[int], str] | None
    conformer_weights: list[float] | None
    preferred_site_types: tuple[str, ...]
    round_robin_sites: bool
    filter_spec: Callable[[PlacementSpec], bool] | None
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET

    def subsample(
        self, pool: list[PlacementSpec], n: int, seed: int
    ) -> list[PlacementSpec]:
        """Stratified subsample of *pool* using this grid's site metadata."""
        return _stratified_sample(
            pool,
            n,
            seed,
            preferred_site_types=self.preferred_site_types,
            round_robin_sites=self.round_robin_sites,
            conformer_weights=self.conformer_weights,
            site_order=self.site_order,
            site_bin_for_index=self.site_bin_for_index,
            ligand_sites=self.ligand_sites,
            void_sites=self.void_sites,
            z_fraction_target=self.z_fraction_target,
        )


def _collect_specs(
    specs: Iterable[PlacementSpec],
    cap: int,
    filter_spec: Callable[[PlacementSpec], bool] | None,
) -> list[PlacementSpec]:
    """Collect up to *cap* specs from *specs*, applying *filter_spec* when set."""
    out: list[PlacementSpec] = []
    for spec in specs:
        if len(out) >= cap:
            break
        if filter_spec is None or filter_spec(spec):
            out.append(spec)
    return out


def _build_pair_metadata(
    site_list: Sequence[int],
    site_type_for_index: Callable[[int], str | None],
    site_is_void_for_index: Callable[[int], bool] | None,
    site_bin_for_index: Callable[[int], str] | None,
    site_clearance_for_index: Callable[[int], float] | None,
    site_is_ligand_for_index: Callable[[int], bool] | None,
) -> tuple[
    list[tuple[int, float]], _PairMeta, list[int], frozenset[int], frozenset[int]
]:
    """Build ``(site, z)`` pairs, pair metadata, priority site order, and role sets."""
    site_z_pairs: list[tuple[int, float]] = []
    pair_bins: list[str] = []
    pair_sites: list[int] = []
    pair_types: list[str] = []
    pair_clearances: list[float] = []
    pair_is_ligand: list[bool] = []
    ligand_sites: set[int] = set()
    void_sites: set[int] = set()
    ranked_sites: list[tuple[tuple[int, float, int], int]] = []

    for pos_i, raw_site in enumerate(site_list):
        site = int(raw_site)
        stype = site_type_for_index(site)
        is_void = (
            bool(site_is_void_for_index(site))
            if site_is_void_for_index is not None
            else stype == "pore"
        )
        if is_void:
            void_sites.add(site)
        is_lig = (
            bool(site_is_ligand_for_index(site))
            if site_is_ligand_for_index is not None
            else False
        )
        if is_lig:
            ligand_sites.add(site)
        clr = (
            float(site_clearance_for_index(site))
            if site_clearance_for_index is not None
            else 0.0
        )
        ranked_sites.append((_bundle_sort_key((is_lig, clr, [pos_i])), site))

        zs = _kept_z_fractions(stype, is_void=is_void)
        n_z = len(zs)
        site_z_pairs.extend((site, float(z)) for z in zs)
        pair_sites.extend([site] * n_z)
        pair_bins.extend([_site_bin_label(site, stype, site_bin_for_index)] * n_z)
        pair_types.extend([str(stype or "none")] * n_z)
        pair_clearances.extend([clr] * n_z)
        pair_is_ligand.extend([is_lig] * n_z)

    meta = _PairMeta(
        bins=pair_bins,
        sites=pair_sites,
        types=pair_types,
        clearances=pair_clearances if site_clearance_for_index is not None else None,
        is_ligand=pair_is_ligand if site_is_ligand_for_index is not None else None,
    )
    return (
        site_z_pairs,
        meta,
        [site for _, site in sorted(ranked_sites)],
        frozenset(ligand_sites),
        frozenset(void_sites),
    )


def _build_dissociative_specs(
    n_hollow_pairs: int,
    n_desired: int,
    seed: int,
    site_type_for_index: Callable[[int], str | None],
    site_bin_for_index: Callable[[int], str] | None,
    preferred_site_types: tuple[str, ...],
    round_robin_sites: bool,
    filter_spec: Callable[[PlacementSpec], bool] | None,
    z_fraction_target: float = _POLICY_PRIOR_Z_FRACTION_TARGET,
    pair_indices: Sequence[int] | None = None,
) -> list[PlacementSpec]:
    """Build stratified dissociative placement specs across hollow site pairs."""
    resolved_pairs = (
        list(pair_indices) if pair_indices is not None else list(range(n_hollow_pairs))
    )
    if not resolved_pairs:
        return []
    # Shuffle pair indices before expanding z so early-cap is not
    # biased toward the first pairs in enumeration order.
    random.Random(seed).shuffle(resolved_pairs)
    items = (
        PlacementSpec(
            0,
            "dissociative",
            False,
            None,
            pair_idx,
            site_type_for_index(pair_idx),
            0.0,
            0.0,
            0.0,
            zfv,
            0,
        )
        for pair_idx, zfv in itertools.product(resolved_pairs, _WALL_Z_FRACTIONS)
    )
    specs = _collect_specs(items, _working_set_cap(n_desired), filter_spec)
    return _stratified_sample(
        specs,
        n_desired,
        seed,
        preferred_site_types=preferred_site_types,
        round_robin_sites=round_robin_sites,
        site_order=resolved_pairs,
        site_bin_for_index=site_bin_for_index,
        void_sites=frozenset(),
        z_fraction_target=z_fraction_target,
    )


def _build_cartesian_pool(
    grid: _BatchGrid,
    *,
    orient: OrientationType,
    tilts: tuple[float, ...],
    azimuths: tuple[float, ...],
    face_flips: tuple[bool, ...],
    n_bind: int,
    pool_seed: int,
    cap: int,
) -> list[PlacementSpec]:
    """Build capped working-set specs for a Cartesian pose grid."""
    n_pairs = len(grid.site_z_pairs)
    n_leading = (
        grid.n_conformers * n_bind * len(face_flips) * len(tilts) * len(azimuths)
    )
    cap = min(cap, n_leading * n_pairs)
    pool_rng = random.Random(pool_seed)
    conformer_fastest = grid.conformer_weights is not None
    flat_indices = _weighted_or_round_robin_flats(
        leading_size=n_leading,
        n_pairs=n_pairs,
        n_conformers=grid.n_conformers,
        cap=cap,
        rng=pool_rng,
        meta=grid.pair_meta,
        best_conformer_index=_best_conformer_index(grid.conformer_weights),
        conformer_weights=grid.conformer_weights,
    )
    # Under weighting, conformer varies fastest so a full walk is not conformer 0 first.
    shape_axes = (
        (n_bind, len(face_flips), len(tilts), len(azimuths), n_pairs, grid.n_conformers)
        if conformer_fastest
        else (
            grid.n_conformers,
            n_bind,
            len(face_flips),
            len(tilts),
            len(azimuths),
            n_pairs,
        )
    )
    stream = _stream_flats(
        flat_indices,
        n_leading * n_pairs,
        pool_rng,
        cap,
        has_filter=grid.filter_spec is not None,
    )

    def _iter_specs() -> Iterator[PlacementSpec]:
        for flat in stream:
            coords = _unravel_product_index(flat, shape_axes)
            if conformer_fastest:
                ei, ff_i, tl_i, az_i, pair_i, ci = coords
            else:
                ci, ei, ff_i, tl_i, az_i, pair_i = coords
            site, z_fraction = grid.site_z_pairs[pair_i]
            yield PlacementSpec(
                ci,
                orient,
                face_flips[ff_i],
                ei if n_bind > 1 else None,
                site,
                grid.site_type_for_index(site),
                tilts[tl_i],
                azimuths[az_i],
                0.0,
                z_fraction,
                0,
            )

    return _collect_specs(_iter_specs(), cap, grid.filter_spec)


def _build_parallel_aromatic_pool(
    grid: _BatchGrid,
    seed: int,
    cap: int,
) -> list[PlacementSpec]:
    """Build capped working-set specs for the parallel flat-aromatic branch."""
    n_pairs = len(grid.site_z_pairs)
    n_par_total = _flat_aromatic_parallel_total(
        n_conformers=grid.n_conformers, n_site_z=n_pairs
    )
    par_rng = random.Random(seed)
    conformer_fastest = grid.conformer_weights is not None
    if grid.conformer_weights is not None:
        par_flats = _weighted_conformer_working_set_flats(
            n_par_total,
            grid.n_conformers,
            cap,
            par_rng,
            grid.conformer_weights,
            flat_from_single=lambda idx, ci: _parallel_single_to_flat(
                idx, ci, n_conformers=grid.n_conformers, n_pairs=n_pairs
            ),
        )
    else:
        par_flats = _working_set_flat_indices(n_par_total, cap, par_rng)

    aip0 = int(_PARALLEL_TILT_AIP_COUNTS[0])
    par_pair_stride = int(grid.n_conformers) * aip0 if conformer_fastest else aip0
    best_ci = _best_conformer_index(grid.conformer_weights)
    par_flats = _ensure_bin_pair_flats(
        par_flats,
        meta=grid.pair_meta,
        n_pairs=n_pairs,
        pair_axis_stride=par_pair_stride,
        cap=cap,
        rng=par_rng,
        forced_offset=best_ci * aip0 if conformer_fastest else 0,
    )
    stream = _stream_flats(
        par_flats,
        n_par_total,
        par_rng,
        cap,
        has_filter=grid.filter_spec is not None,
    )
    items = (
        PlacementSpec(
            ci,
            "parallel",
            ff,
            None,
            si,
            grid.site_type_for_index(si),
            tl,
            azv,
            aip,
            zfv,
            0,
        )
        for flat in stream
        for ci, ff, tl, azv, zfv, aip, si in (
            _unravel_parallel_flat(
                flat,
                n_conformers=grid.n_conformers,
                site_z_pairs=grid.site_z_pairs,
                conformer_fastest=conformer_fastest,
            ),
        )
    )
    return _collect_specs(items, cap, grid.filter_spec)


def _build_flat_aromatic_specs(
    grid: _BatchGrid,
    n_binders: int,
    parallel_fraction: float,
    n_desired: int,
    seed: int,
) -> list[PlacementSpec]:
    """Build combined parallel + EN-down specs for a flat aromatic molecule."""
    n_par = max(0, min(int(round(n_desired * parallel_fraction)), n_desired))
    n_en = n_desired - n_par
    shared_cap = _working_set_cap(n_desired)
    en_seed = seed + _POLICY_BRANCH_SEED_STEP

    def _en() -> list[PlacementSpec]:
        return _build_cartesian_pool(
            grid,
            orient="EN-down",
            tilts=_TILT_FULL,
            azimuths=_AZIMUTH,
            face_flips=(False,),
            n_bind=max(n_binders, 1),
            pool_seed=en_seed,
            cap=shared_cap,
        )

    # Build a 0-quota branch lazily only if the active branch falls short.
    par_pool = (
        _build_parallel_aromatic_pool(grid, seed, shared_cap) if n_par > 0 else None
    )
    en_pool = _en() if n_en > 0 else None
    n_par_take = min(n_par, len(par_pool)) if par_pool is not None else 0
    n_en_take = min(n_en, len(en_pool)) if en_pool is not None else 0
    deficit = n_desired - (n_par_take + n_en_take)
    if deficit > 0:
        if par_pool is None:
            par_pool = _build_parallel_aromatic_pool(grid, seed, shared_cap)
        par_extra = min(deficit, len(par_pool) - n_par_take)
        n_par_take += par_extra
        deficit -= par_extra
        if deficit > 0:
            if en_pool is None:
                en_pool = _en()
            n_en_take += min(deficit, len(en_pool) - n_en_take)

    out: list[PlacementSpec] = []
    for pool, take, sub_seed in (
        (par_pool, n_par_take, seed),
        (en_pool, n_en_take, en_seed),
    ):
        if take > 0 and pool is not None:
            out.extend(grid.subsample(pool, take, sub_seed))
    return out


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
    dissociative_pair_indices: Sequence[int] | None = None,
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
    z_target = float(z_fraction_target)
    n_desired = min(max(0, int(n_desired)), _MAX_MATERIALIZED_SPECS_CAP)
    if n_desired <= 0 or (not dissociative and int(n_conformers) <= 0):
        return []

    if dissociative:
        specs = _build_dissociative_specs(
            n_hollow_pairs,
            n_desired,
            seed,
            site_type_for_index,
            site_bin_for_index,
            preferred_site_types,
            round_robin_sites,
            filter_spec,
            z_fraction_target=z_target,
            pair_indices=dissociative_pair_indices,
        )
    else:
        conformer_weights = resolve_conformer_weights(
            n_conformers=n_conformers,
            conformer_energies=conformer_energies,
            conformer_weighting=conformer_weighting,
            boltzmann_temperature=boltzmann_temperature,
        )
        site_z_pairs, pair_meta, site_order, ligand_sites, void_sites = (
            _build_pair_metadata(
                site_indices if site_indices else [-1],
                site_type_for_index,
                site_is_void_for_index,
                site_bin_for_index,
                site_clearance_for_index,
                site_is_ligand_for_index,
            )
        )
        grid = _BatchGrid(
            n_conformers=n_conformers,
            site_z_pairs=site_z_pairs,
            pair_meta=pair_meta,
            site_order=site_order,
            ligand_sites=ligand_sites,
            void_sites=void_sites,
            site_type_for_index=site_type_for_index,
            site_bin_for_index=site_bin_for_index,
            conformer_weights=conformer_weights,
            preferred_site_types=preferred_site_types,
            round_robin_sites=round_robin_sites,
            filter_spec=filter_spec,
            z_fraction_target=z_target,
        )
        if flat_aromatic:
            specs = _build_flat_aromatic_specs(
                grid, n_binders, parallel_fraction, n_desired, seed
            )
        else:
            orient, tilts, azimuths, face_flips, n_bind = _standard_grid_axes(
                shape, n_binders, asymmetric_linear=asymmetric_linear
            )
            pool = _build_cartesian_pool(
                grid,
                orient=orient,
                tilts=tilts,
                azimuths=azimuths,
                face_flips=face_flips,
                n_bind=n_bind,
                pool_seed=seed,
                cap=_working_set_cap(n_desired),
            )
            specs = grid.subsample(pool, n_desired, seed)

    for i, spec in enumerate(specs):
        spec.placement_index = i

    return specs[:n_desired]
