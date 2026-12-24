"""Parallel workers run the thread budget they are given (qed_nlce/core/workers.py).

OpenMP and BLAS read ``OMP_NUM_THREADS`` and the other thread variables once, when they load, and a spawned worker
loads them (through numpy) before any of its own code runs. Up to 1.0.0 the pool initializer set the variables inside
each worker, too late: the workers kept the job's thread count (8 workers x 16 threads on 16 cores), and on that
oversubscribed node one 8-site triangular cluster's eigenvalues differed in their last bit between repeats of the
same run (the order-4 specific heat by up to 2.2e-12).

Pure tests (no qed): a worker's start environment, which ``/proc/self/environ`` shows (later changes of
``os.environ`` do not reach it), carries the budget whatever the parent's value, and the parent's values come back
after the pool; wrong pool sizes are refused; no other code in the package makes a process pool or names a thread
variable, so no second way of starting workers can come back. With qed: the workers of a triangular ``--parallel``
run report the threads of their budget, and repeats of the run, started with the parent's ``OMP_NUM_THREADS`` at twice
the cores (at least 16), give the same bits as a run started with 1.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from qed_nlce.core.workers import THREAD_VARIABLES, spawn_pool

REPO = Path(__file__).resolve().parents[1]
START_ENV = Path("/proc/self/environ")


def _start_env(blob: bytes) -> dict:
    return dict(item.split("=", 1) for item in blob.decode("utf-8", "replace").split("\0") if "=" in item)


@pytest.mark.skipif(not START_ENV.exists(), reason="needs /proc/self/environ (Linux)")
@pytest.mark.parametrize("parent", ["16", None])
def test_spawned_workers_start_with_their_thread_budget(monkeypatch, parent):
    for k in THREAD_VARIABLES:
        if parent is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, parent)
    with spawn_pool(3, 2) as pool:
        envs = [_start_env(f.result()) for f in [pool.submit(START_ENV.read_bytes) for _ in range(6)]]
    for env in envs:
        assert {k: env.get(k) for k in THREAD_VARIABLES} == {k: "2" for k in THREAD_VARIABLES}
    assert {k: os.environ.get(k) for k in THREAD_VARIABLES} == {k: parent for k in THREAD_VARIABLES}


@pytest.mark.parametrize("workers, threads", [(0, 1), (2, 0), (2, -1), (2.0, 1), (2, True), ("2", 1)])
def test_spawn_pool_refuses_wrong_sizes(workers, threads):
    with pytest.raises(ValueError, match="must be a positive integer"):
        with spawn_pool(workers, threads):
            pass


# MPI ranks are started by the launcher (mpiexec, srun), which decides their environment; the rank sets the
# variables after its runtimes have loaded, so its thread count is the launch environment's. Kept until that path
# is reworked; listed here so that it is the only exception.
THREAD_VARIABLE_EXCEPTIONS = {"qed_nlce/core/mpi_dispatch.py"}
POOL_CALL = re.compile(r"ProcessPoolExecutor\(|\bPool\(|get_context\(|\binitializer\s*=")


def test_every_worker_pool_comes_from_spawn_pool():
    owner = "qed_nlce/core/workers.py"
    pools, names = [], []
    for path in sorted([*REPO.glob("qed_nlce/**/*.py"), *REPO.glob("scripts/**/*.py")]):
        rel = path.relative_to(REPO).as_posix()
        if rel == owner:
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if POOL_CALL.search(line):
                pools.append(f"{rel}:{n}: {line.strip()}")
            if rel not in THREAD_VARIABLE_EXCEPTIONS and any(v in line for v in THREAD_VARIABLES):
                names.append(f"{rel}:{n}: {line.strip()}")
    assert not pools, ("make worker processes with qed_nlce.core.workers.spawn_pool, which starts each worker with "
                       "its thread budget; found:\n" + "\n".join(pools))
    assert not names, ("thread variables are set only by qed_nlce.core.workers.spawn_pool, before a worker starts "
                       "(OpenMP and BLAS read them once, when they load); found:\n" + "\n".join(names))


# ------------------------------------------------------------------------------------------- with qed

# 8 workers, one thread each by the budget. The four couplings and the field leave no symmetry, so every cluster with a
# bond is one dense block, which qed solves with all threads of the worker. With OpenBLAS the last bits of every 9-site
# cluster then depend on their number; other libraries can give the same bits for any number, so the test reads the
# number as well.
TRI_VARIED = ["--geometry=triangular_triangle", "--pipeline=full_ed", "--max_order=4", "--model=anisotropic", "--Jzz=1",
              "--Jpm=0.2", "--Jpmpm=0.1", "--Jzpm=0.1", "--h=0.3", "--thermo", "--device=cpu", "--no_cache",
              "--parallel", "--num_cores=8"]
PROPS = ("energy", "specific_heat", "entropy")


def _cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def test_triangular_parallel_repeats_give_the_same_bits(tmp_path, monkeypatch, capfd):
    pytest.importorskip("qed")
    pytest.importorskip("pynauty")
    pytest.importorskip("h5py")
    import qed_nlce
    from qed_nlce.cli import main as nlce_main
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    monkeypatch.setenv("QED_NLCE_TMPDIR", str(scratch))
    monkeypatch.setenv("OMP_DISPLAY_ENV", "true")                # each worker's OpenMP prints its settings as it loads
    for k in ("OMP_PLACES", "OMP_PROC_BIND", "GOMP_CPU_AFFINITY"):
        monkeypatch.delenv(k, raising=False)                     # else also lists of cores, which can run into a count

    def run(name, threads):
        monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
        out = tmp_path / name
        assert nlce_main([*TRI_VARIED, f"--base_dir={out}"]) == 0
        # the workers' own lines begin with a blank; those of the cluster generator are in the run's log, behind a date
        printed = re.findall(r"^ .*OMP_NUM_THREADS ?= ?'(\d+)'", capfd.readouterr().err, re.M)
        assert set(printed) == {"1"}, "threads of the workers"
        return qed_nlce.load(out)[0]

    ref = run("one_thread", 1)
    for i in range(3):
        p = run(f"many_threads_{i}", max(2 * _cores(), 16))
        np.testing.assert_array_equal(p["T"], ref["T"])
        for prop in PROPS:
            for what in ("partial", "value"):
                np.testing.assert_array_equal(p[prop][what], ref[prop][what], err_msg=f"repeat {i}: {prop} {what}")
