"""Conservative parallelism limits.

Estimators that can use several workers read their limit from here. The
default is two. ``CREDIT_RISK_MAX_WORKERS`` overrides it with a positive
integer, and a larger value is the caller's choice, not the default.

``bounded_threads`` caps the OpenMP and BLAS pools of the running process
for the duration of a block. Setting ``OMP_NUM_THREADS`` after NumPy or
scikit-learn has loaded does not resize a pool that already exists, so the
cap is applied to the loaded pools. The cap does not change a fitted
probability model's specification. It limits how many threads compute it.

Entering ``bounded_threads`` also sets ``LOKY_MAX_CPU_COUNT`` for this process
when the caller has not set it. The joblib backend that scikit-learn uses
then takes its core count from the worker limit and does not have to
detect physical cores by running a system command. The variable is a process
setting. Nothing outside the running process is changed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from threadpoolctl import threadpool_limits

DEFAULT_MAX_WORKERS = 2
WORKER_ENVIRONMENT_VARIABLE = "CREDIT_RISK_MAX_WORKERS"
CORE_COUNT_VARIABLE = "LOKY_MAX_CPU_COUNT"

__all__ = [
    "DEFAULT_MAX_WORKERS",
    "WORKER_ENVIRONMENT_VARIABLE",
    "bounded_threads",
    "worker_limit",
]


def worker_limit() -> int:
    """Return the configured worker count, at least one.

    An unset variable gives ``DEFAULT_MAX_WORKERS``. A value that is not a
    positive integer is an error. It is not silently replaced.
    """
    raw = os.environ.get(WORKER_ENVIRONMENT_VARIABLE)
    if raw is None or raw.strip() == "":
        return DEFAULT_MAX_WORKERS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{WORKER_ENVIRONMENT_VARIABLE} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{WORKER_ENVIRONMENT_VARIABLE} must be a positive integer")
    return value


@contextmanager
def bounded_threads(limit: int | None = None) -> Iterator[int]:
    """Cap OpenMP and BLAS threads to ``limit`` or the configured worker count."""
    count = worker_limit() if limit is None else int(limit)
    if count < 1:
        raise ValueError("a thread limit must be a positive integer")
    os.environ.setdefault(CORE_COUNT_VARIABLE, str(count))
    with threadpool_limits(limits=count):
        yield count
