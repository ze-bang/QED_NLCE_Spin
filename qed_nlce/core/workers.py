"""Process pools for per-cluster work, with a fixed BLAS/OpenMP thread budget per worker.

Every pool of worker processes in the package comes from :func:`spawn_pool`. Each worker is a fresh interpreter
(``spawn`` start method) that starts with ``threads_per_worker`` in every thread variable of
:data:`THREAD_VARIABLES`.

The variables must be in the environment the worker *starts* with. OpenMP and BLAS runtimes (libgomp, OpenBLAS,
BLIS, FlexiBLAS) read them once, when they load, and a spawned worker loads them, through numpy, while it unpickles
its first task, before any pool initializer or task code runs. Setting them inside the worker therefore changes
nothing: the worker kept the parent's thread count (for example a job's ``OMP_NUM_THREADS=16``, so 8 workers ran
16 threads each on 16 cores), and with that many threads on an oversubscribed node the same cluster's eigenvalues
could differ in their last bit from run to run.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import multiprocessing
import os
from typing import Iterator

#: The thread-count variables a worker starts with (OpenMP, MKL, OpenBLAS, BLIS, FlexiBLAS, numexpr, Accelerate).
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "FLEXIBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@contextlib.contextmanager
def spawn_pool(workers: int, threads_per_worker: int) -> Iterator[cf.ProcessPoolExecutor]:
    """A ``ProcessPoolExecutor`` of at most ``workers`` spawned processes, each running ``threads_per_worker``
    BLAS/OpenMP threads.

    While the pool is open, this process's own environment carries the thread variables, so that every worker,
    including one started late, inherits them when it starts; the previous values (or their absence) come back
    when the pool closes. A worker that dies abruptly (native crash, out-of-memory kill) raises
    ``concurrent.futures.process.BrokenProcessPool`` in the caller instead of hanging.
    """
    for name, value in (("workers", workers), ("threads_per_worker", threads_per_worker)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"spawn_pool: {name} must be a positive integer, got {value!r}")
    saved = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    os.environ.update({k: str(threads_per_worker) for k in THREAD_VARIABLES})
    try:
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            yield pool
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
