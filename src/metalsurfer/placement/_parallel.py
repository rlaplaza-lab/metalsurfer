"""Joblib-style worker resolution for threaded placement / site stages."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from .._numeric_defaults import DEFAULT_N_JOBS

__all__ = ["DEFAULT_N_JOBS", "parallel_map", "resolve_materialize_workers"]

_PARALLEL_BATCH_MULTIPLIER: int = 4


def _available_cpu_count() -> int:
    """Return process-usable CPU count respecting cgroup and affinity masks."""
    proc_cpus = getattr(os, "process_cpu_count", None)
    if callable(proc_cpus):
        count = proc_cpus()
        if isinstance(count, int) and count > 0:
            return count
    get_affinity = getattr(os, "sched_getaffinity", None)
    if callable(get_affinity):
        try:
            affinity = get_affinity(0)
            if len(affinity) > 0:
                return len(affinity)
        except OSError:
            pass
    return os.cpu_count() or 1


def resolve_materialize_workers(
    n_jobs: int = DEFAULT_N_JOBS,
    *,
    n_tasks: int | None = None,
    cpu_count: int | None = None,
) -> int:
    """Resolve joblib-style ``n_jobs`` to a concrete thread-pool size.

    ``1`` is serial, ``>1`` is that many workers, ``-1`` uses all CPUs, and
    values ``< -1`` use ``max(1, cpu_count + 1 + n_jobs)`` (so ``-2`` is all
    but one CPU, matching :data:`DEFAULT_N_JOBS`). When ``n_tasks`` is set,
    the result is capped at ``n_tasks``.

    Parameters
    ----------
    n_jobs
        Number of parallel workers (joblib convention).
    n_tasks
        Optional cap on workers based on task count.
    cpu_count
        Optional CPU count override.
    """
    if isinstance(n_jobs, bool) or n_jobs == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    cpus = cpu_count if cpu_count is not None else _available_cpu_count()
    cpus = max(int(cpus), 1)
    if n_jobs < 0:
        workers = cpus + 1 + int(n_jobs) if n_jobs < -1 else cpus
        workers = max(1, workers)
    else:
        workers = max(1, int(n_jobs))
    if n_tasks is not None:
        workers = min(workers, max(1, int(n_tasks)))
    return workers


def parallel_map[T, R](
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    n_jobs: int = DEFAULT_N_JOBS,
    min_tasks: int = 2,
    n_tasks: int | None = None,
) -> list[R]:
    """Map *fn* in order. Serial when workers are 1 or *n_tasks* < *min_tasks*.

    *n_tasks* defaults to ``len(items)`` so chunked work can keep the original
    task count for the cutoff.
    """
    sequenced = list(items)
    count = len(sequenced) if n_tasks is None else int(n_tasks)
    workers = resolve_materialize_workers(n_jobs, n_tasks=count)
    if len(sequenced) <= 1 or workers <= 1 or count < min_tasks:
        return [fn(item) for item in sequenced]
    workers = min(workers, len(sequenced))
    target_batches = max(1, _PARALLEL_BATCH_MULTIPLIER * workers)
    batch_size = max(1, (len(sequenced) + target_batches - 1) // target_batches)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        if batch_size == 1:
            futures = [pool.submit(fn, item) for item in sequenced]
            results = [fut.result() for fut in futures]
        else:

            def _run_batch(batch: list[T]) -> list[R]:
                return [fn(item) for item in batch]

            batches = [
                sequenced[idx : idx + batch_size]
                for idx in range(0, len(sequenced), batch_size)
            ]
            batch_futures = [pool.submit(_run_batch, b) for b in batches]
            results = [res for fut in batch_futures for res in fut.result()]
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return results
