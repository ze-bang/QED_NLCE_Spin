"""High-level NLCE workflow orchestrator.

:class:`NLCEWorkflow` composes one :class:`Geometry` with one :class:`Pipeline` and runs every parameter point of a
run (one point, or the rows of a ``--points`` table) through the four steps:

  1. **Cluster generation** -- ``Geometry.generate_clusters``, once per run and cluster set: points whose
     Hamiltonians need the same clusters (same generation signature) share them. A rerun into the same output
     restores the stored cluster list from ``nlce.h5`` instead of enumerating again.
  2. **Hamiltonian preparation** -- ``Geometry.prepare_hamiltonian`` (one call per cluster and point).
  3. **Exact diagonalization** -- per cluster, ``Pipeline.make_ed_options(args, num_sites)`` and
     :func:`qed_nlce.core.run_ed_in_process` (the ``qed`` package, in-process; the eigenvalue cache makes repeated
     Hamiltonians free).
  4. **NLCE summation** -- ``Pipeline.summarize`` (the kernels in :mod:`qed_nlce.run`, in-process).

Output (:mod:`qed_nlce.results`): the run's folder (``--base_dir``) receives exactly ``nlce.h5`` (one group per
point, the cluster list once) and ``nlce.log``. Every intermediate file goes to a temporary folder
(``$QED_NLCE_TMPDIR``, else node-local ``$SLURM_TMPDIR`` or ``$TMPDIR``, else the system default; a hidden folder in
the output folder for ``--mpi``, where every rank must see it). It is removed when the run ends, and kept, and
named in ``nlce.log``, when a point fails. Points already complete in ``nlce.h5`` are skipped, so an interrupted
grid resumes when resubmitted.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import multiprocessing
import os
import shutil
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from .dense_ed import assert_qed_available, can_run_in_process, run_ed_in_process
from .cache import EigenvalueCache, SubclusterCache, default_cache_dir
from .ed_runner import EDOptions
from .geometry import Geometry
from .io import (
    ClusterEntry,
    count_sites_in_info_file,
    get_cluster_files,
    setup_logging,
)
from .mpi_dispatch import mpi_available, scatter_ed_jobs, is_rank_zero, barrier, bcast
from .pipeline import Pipeline
from ..results import (H5_NAME, LOG_NAME, ResultsFile, cluster_dir_files, jsonable, point_key,
                       t3_commit, write_cluster_dir)


__all__ = ["NLCEWorkflow", "Point", "PointFailed", "model_params"]


class PointFailed(RuntimeError):
    """A parameter point could not be computed; its temporary folder is kept and named in nlce.log."""


@dataclass
class Point:
    """One parameter point of a run: its table row (0 for a single point), model parameters and arguments."""
    row: int
    params: dict
    args: argparse.Namespace = field(repr=False)


def model_params(geometry: Geometry, args: argparse.Namespace) -> dict:
    """The geometry's model options (every option its ``add_arguments`` defines) and their values in ``args``."""
    p = argparse.ArgumentParser(add_help=False)
    before = {a.dest for a in p._actions}
    geometry.add_arguments(p)
    dests = [a.dest for a in p._actions if a.dest not in before]
    return {d: getattr(args, d) for d in dests if hasattr(args, d)}


def _tmp_parent() -> Optional[str]:
    for var in ("QED_NLCE_TMPDIR", "SLURM_TMPDIR", "TMPDIR"):
        d = os.environ.get(var)
        if d and os.path.isdir(d):
            return d
    return None


def _basis_worker(payload: tuple) -> bool:
    """Pure function form of one basis precompute call."""
    geometry, args, cluster_id, order, ham_subdir = payload
    return geometry.precompute_basis(args, cluster_id, order, ham_subdir)


# ---------------------------------------------------------------------------
# Parallel-ED worker (spawn-safe; reconstructs the cache from cache_dir).
# ---------------------------------------------------------------------------


@dataclass
class _EDPayload:
    """Picklable per-cluster ED job description for the spawn-Pool."""
    ham_subdir: str
    ed_subdir: str
    num_sites: int
    options: EDOptions
    log_tag: str
    cache_dir: Optional[str]
    cache_enabled: bool
    cache_key_extras: dict


def _ed_pool_initializer(omp_threads: int) -> None:
    """Pin BLAS/OMP threading inside each worker.

    Set BEFORE the worker imports ``qed`` / numpy / scipy so MKL,
    OpenBLAS, and OpenMP all initialise with the correct per-worker
    thread budget. Avoids the ``num_workers * total_cores`` thread
    explosion that otherwise destroys parallel scaling.
    """
    val = str(max(1, int(omp_threads)))
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[k] = val


def _ed_worker(payload: _EDPayload) -> tuple[str, bool, Optional[str]]:
    """Run ED for one cluster in a fresh worker process.

    Each worker imports ``qed`` lazily on first call, by which point
    the pool initializer has already pinned the BLAS/OMP thread
    counts. Cache instance is reconstructed locally because pickling
    the parent's :class:`EigenvalueCache` is unnecessary (it is just
    constructor args + a stats counter we don't aggregate cross-
    process).
    """
    try:
        cache = EigenvalueCache(
            payload.cache_dir or default_cache_dir(),
            enabled=payload.cache_enabled,
        )
        ok = run_ed_in_process(
            payload.ham_subdir, payload.ed_subdir,
            payload.num_sites, payload.options,
            log_tag=payload.log_tag,
            cache=cache, cache_key_extras=payload.cache_key_extras,
        )
        return (payload.log_tag, bool(ok), None)
    except Exception as exc:  # noqa: BLE001
        return (payload.log_tag, False, f"{type(exc).__name__}: {exc}")


class NLCEWorkflow:
    """One ``Geometry`` × one ``Pipeline`` over one or more parameter points = one NLCE run."""

    def __init__(
        self,
        geometry: Geometry,
        pipeline: Pipeline,
        args: argparse.Namespace,
        points: Optional[list] = None,
    ):
        # Fail fast: both ED tiers (exact qed.spectrum + OFTLM) need
        # the qed C++ package. Check before any cluster work starts, not
        # lazily on the first large cluster hours into an order-8 run.
        assert_qed_available()

        self.geometry = geometry
        self.pipeline = pipeline
        self.base_args = args
        self.args = args
        self.points: list[Point] = list(points) if points else [Point(0, model_params(geometry, args), args)]

        self.out_dir = os.path.abspath(args.base_dir)
        self.h5_path = os.path.join(self.out_dir, H5_NAME)
        self.log_path = os.path.join(self.out_dir, LOG_NAME)

        # On-disk caches (eigenvalue + subcluster). Disabled when the
        # user passes --no_cache; otherwise default to either the
        # explicit --cache_dir, the QED_NLCE_CACHE env var, or
        # ~/.cache/qed_nlce/.
        cache_enabled = not bool(getattr(args, "no_cache", False))
        cache_dir = getattr(args, "cache_dir", None) or default_cache_dir()
        self.eig_cache = EigenvalueCache(cache_dir, enabled=cache_enabled)
        self.subcluster_cache = SubclusterCache(cache_dir, enabled=cache_enabled)
        if cache_enabled:
            logging.getLogger().debug("Using NLCE cache dir: %s", cache_dir)

        self.results: Optional[ResultsFile] = None
        self.tmp_root: Optional[str] = None
        self.n_cluster_generations = 0        # cluster sets this run enumerated (tests assert on it)
        self.computed: list[str] = []         # point groups this run wrote
        self.failed: list[tuple] = []         # (row, params, kept folder, reason)
        self._sets: dict[str, tuple] = {}     # signature JSON -> (set name, cluster_dir, cluster_info_dir)
        self.cluster_dir = self.cluster_info_dir = self.ham_dir = self.ed_dir = None

    # ------------------------------------------------------------------ run

    def run(self) -> int:
        """Compute every point not yet in ``nlce.h5``. Returns 0, or 1 when a point failed."""
        use_mpi = bool(getattr(self.args, "mpi", False)) and mpi_available()
        rank0 = is_rank_zero()

        todo, tmp_root = None, None
        if rank0:
            os.makedirs(self.out_dir, exist_ok=True)
            setup_logging(self.log_path)
            self._banner_top()
            self.results = ResultsFile(
                self.h5_path, "geometry",
                {"geometry": self.geometry.name, "pipeline": self.pipeline.name}, log=logging.info)
            done = self.results.finished()
            todo, seen = [], set()
            for k, pt in enumerate(self.points):
                key = point_key(vars(pt.args))
                if key in done or key in seen:
                    logging.info("Point %d of %d (row %d) is already in %s (/points/%s): skipped.",
                                 k + 1, len(self.points), pt.row, H5_NAME, done.get(key, "this run"))
                    continue
                seen.add(key)
                todo.append((k, key))
            if todo:
                if use_mpi:     # every rank must see the folder: a hidden one in the output folder
                    tmp_root = tempfile.mkdtemp(prefix=".nlce_tmp-", dir=self.out_dir)
                else:
                    tmp_root = tempfile.mkdtemp(prefix="qed_nlce-", dir=_tmp_parent())
                logging.info("%d of %d points to compute; intermediate files in %s",
                             len(todo), len(self.points), tmp_root)
            else:
                logging.info("Every point is already in %s; nothing to compute.", self.h5_path)
        if use_mpi:
            todo, tmp_root = bcast((todo, tmp_root))
        self.tmp_root = tmp_root

        old_handler = None
        if threading.current_thread() is threading.main_thread():
            def _on_term(signum, frame):  # scancel / time limit: stop like Ctrl-C, so the run cleans up
                raise KeyboardInterrupt(f"signal {signum}")
            old_handler = signal.signal(signal.SIGTERM, _on_term)
        interrupted = False
        try:
            for n, (k, key) in enumerate(todo or (), 1):
                self._run_point(self.points[k], key, n, len(todo), use_mpi, rank0)
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if old_handler is not None:
                signal.signal(signal.SIGTERM, old_handler)
            self.args = self.base_args
            if rank0:
                self._finish(interrupted)
            if use_mpi:
                barrier()
        return 1 if self.failed else 0

    def _run_point(self, pt: Point, key: str, n: int, total: int, use_mpi: bool, rank0: bool) -> None:
        self.args = pt.args
        t0 = time.monotonic()
        point_dir = os.path.join(self.tmp_root, f"point_{pt.row:06d}")
        self.ham_dir = os.path.join(point_dir, "hamiltonians")
        self.ed_dir = os.path.join(point_dir, "ed_results")
        ok, reason, set_name, clusters = True, None, None, None
        if rank0:
            logging.info("=" * 80)
            logging.info("Point %d of %d (table row %d): %s", n, total, pt.row, _short(pt.params))
            logging.info("=" * 80)
            try:
                os.makedirs(self.ham_dir, exist_ok=True)
                os.makedirs(self.ed_dir, exist_ok=True)
                set_name = self._cluster_set()
                clusters = self._discover_clusters()
                self._step2_hamiltonians(clusters)
                if self.pipeline.needs_basis_precompute(self.args) and not getattr(
                    self.args, "skip_basis_precompute", False
                ):
                    self._step2_5_basis_precompute(clusters)
            except Exception as exc:  # noqa: BLE001 - one point's failure must not stop the grid
                ok, reason = False, _reason(exc)
        if use_mpi:
            ok, self.cluster_info_dir = bcast((ok, self.cluster_info_dir))
            if ok and not rank0:
                clusters = get_cluster_files(self.cluster_info_dir)

        n_ok = n_total = None
        if ok:
            try:
                n_ok, n_total = self._step3_ed(clusters)
            except Exception as exc:  # noqa: BLE001
                ok, reason = False, _reason(exc)
            if use_mpi:
                barrier()
            # The per-store eviction check never fires in the parallel/MPI ED paths (a fresh cache
            # object per cluster job), so apply the budget once here, from the process owning the run.
            if rank0:
                self.eig_cache.enforce_budget()

        if not rank0:
            return
        if ok:
            try:
                data = self._step4_summation()
                extra = {"n_clusters": len(clusters)}
                if n_ok is not None and n_ok < n_total:
                    extra["ed_clusters_failed"] = int(n_total - n_ok)
                name = self.results.write_point(
                    key, params=pt.params, args=jsonable(vars(pt.args)), data=data, row=pt.row,
                    cluster_set=set_name, seconds=time.monotonic() - t0, extra_attrs=extra)
                self.computed.append(name)
                logging.info("Point %d of %d written to %s as /points/%s (%.1f s).",
                             n, total, H5_NAME, name, time.monotonic() - t0)
                shutil.rmtree(point_dir, ignore_errors=True)
                return
            except Exception as exc:  # noqa: BLE001
                ok, reason = False, _reason(exc)
        self.failed.append((pt.row, pt.params, point_dir, reason))
        logging.error("Point %d of %d (table row %d) FAILED: %s", n, total, pt.row, reason)
        logging.error("Its intermediate files are kept in %s", point_dir)

    def _finish(self, interrupted: bool) -> None:
        tmp = self.tmp_root
        if self.failed:
            logging.error("=" * 80)
            logging.error("%d point(s) failed; %d written to %s this run. Intermediate files kept in %s:",
                          len(self.failed), len(self.computed), self.h5_path, tmp)
            for row, params, folder, reason in self.failed:
                logging.error("  row %d %s: %s -> %s", row, _short(params), reason, folder)
            logging.error("Resubmit the same command to retry them: finished points are skipped.")
        elif tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
            if interrupted:
                logging.warning("Run interrupted after %d point(s); removed %s. Resubmit the same command to "
                                "resume: finished points are skipped.", len(self.computed), tmp)
        if not interrupted:
            self._banner_bottom()

    # ----------------------------------------------------------- helpers

    def _banner_top(self) -> None:
        logging.info("=" * 80)
        logging.info(
            "NLCE workflow:  geometry=%s  pipeline=%s  QED_NLCE_Spin %s",
            self.geometry.name, self.pipeline.name, t3_commit(),
        )
        logging.info("  max_order=%d  points=%d  output=%s", self.args.max_order, len(self.points),
                     self.h5_path)
        logging.info("=" * 80)

    def _banner_bottom(self) -> None:
        logging.info("=" * 80)
        logging.info("NLCE workflow completed: %d point(s) computed, %d failed.", len(self.computed),
                     len(self.failed))
        logging.info("Results in: %s", self.h5_path)
        logging.info("=" * 80)

    def _discover_clusters(self) -> list[ClusterEntry]:
        if not os.path.exists(self.cluster_info_dir):
            raise PointFailed(f"cluster info directory not found: {self.cluster_info_dir}")
        clusters = get_cluster_files(self.cluster_info_dir)
        if not clusters:
            raise PointFailed(f"no cluster files in {self.cluster_info_dir}")
        logging.info("Discovered %d clusters in %s", len(clusters), self.cluster_info_dir)
        return clusters

    def _ham_subdir_for(self, cluster: ClusterEntry) -> str:
        return os.path.join(
            self.ham_dir, f"cluster_{cluster.cluster_id}_order_{cluster.order}"
        )

    def _ed_subdir_for(self, cluster: ClusterEntry) -> str:
        return os.path.join(
            self.ed_dir, f"cluster_{cluster.cluster_id}_order_{cluster.order}"
        )

    # ------------------------------------------------------------ step 1

    # Parameters that determine the cluster set (NOT coupling values --
    # those only affect the Hamiltonian/ED steps). A marker file with
    # this payload makes cluster generation resumable: rerunning after a
    # crash later in the pipeline skips the (expensive at order >= 7)
    # regeneration instead of silently redoing all of it.
    def _generation_marker_payload(self) -> dict:
        payload = {
            "geometry": self.geometry.name,
            "max_order": int(self.args.max_order),
            # model selects bond-colored dedup on triangular geometries
            "model": getattr(self.args, "model", None),
            # sublattice-coloured dedup on the pyrochlore (field / sublattice-dependent couplings)
            "color_sublattice": bool(getattr(self.geometry, "needs_sublattice_coloring", lambda a: False)(self.args)),
        }
        # Everything else that fixes the cluster set (dedup group, site clusters, generator
        # version): a cluster directory made for another Hamiltonian symmetry must never be reused.
        sig = getattr(self.geometry, "generation_signature", None)
        if sig is not None:
            payload.update(sig(self.args))
        return payload

    def _cluster_set(self) -> str:
        """Make this point's cluster list available in the temporary folder: enumerate it once per run and
        signature, or restore it from nlce.h5 when an earlier run stored it. Returns the set's name there."""
        sig = self._generation_marker_payload()
        sig_s = json.dumps(jsonable(sig), sort_keys=True)
        if sig_s in self._sets:
            name, self.cluster_dir, self.cluster_info_dir = self._sets[sig_s]
            return name
        base = os.path.join(self.tmp_root, f"clusters_{len(self._sets)}")
        order = self.args.max_order
        self.cluster_dir = os.path.join(base, f"{self.geometry.cluster_dir_prefix}{order}")
        self.cluster_info_dir = self.geometry.cluster_info_path(base, order)
        name = self.results.cluster_set(sig)
        if name is not None:
            files = self.results.cluster_files(name)
            write_cluster_dir(files, self.cluster_info_dir)
            logging.info("Cluster set %s (%s) restored from %s: %d files, not enumerated again.",
                         name, sig_s, H5_NAME, len(files))
        else:
            self._step1_clusters()
            name = self.results.add_cluster_set(sig, cluster_dir_files(self.cluster_info_dir))
            logging.info("Cluster set %s (%s) stored in %s.", name, sig_s, H5_NAME)
        self._sets[sig_s] = (name, self.cluster_dir, self.cluster_info_dir)
        return name

    def _step1_clusters(self) -> None:
        logging.info("Step 1: Cluster generation (%s)", self.geometry.name)
        self.n_cluster_generations += 1
        ok = self.geometry.generate_clusters(self.args, self.args.max_order, self.cluster_dir)
        if not ok:
            raise PointFailed(f"cluster generation failed for geometry={self.geometry.name}")
        # Subcluster-table cache: persist a freshly generated subclusters_info.txt; if the generator
        # skipped that step (or its output is empty), try the cache.
        try:
            sub_info = os.path.join(self.cluster_info_dir, "subclusters_info.txt")
            if os.path.isfile(sub_info) and os.path.getsize(sub_info) > 0:
                self.subcluster_cache.store(
                    self.geometry.name, self.args.max_order, self.cluster_info_dir,
                )
            else:
                self.subcluster_cache.lookup(
                    self.geometry.name, self.args.max_order, self.cluster_info_dir,
                )
        except Exception as exc:
            logging.debug("subcluster cache hook failed: %s", exc)

    # ------------------------------------------------------------ step 2

    def _step2_hamiltonians(self, clusters: list[ClusterEntry]) -> None:
        logging.info("=" * 80)
        logging.info("Step 2: Hamiltonian preparation (%d clusters)", len(clusters))
        logging.info("=" * 80)
        try:
            from tqdm import tqdm  # noqa: F401
            iterable = tqdm(clusters, desc="Preparing Hamiltonians")
        except ImportError:
            iterable = clusters
        for cluster in iterable:
            ham_subdir = self._ham_subdir_for(cluster)
            os.makedirs(ham_subdir, exist_ok=True)
            ok = self.geometry.prepare_hamiltonian(
                self.args, cluster.cluster_id, cluster.order, cluster.path, ham_subdir,
            )
            if not ok:
                logging.warning(
                    "Hamiltonian prep failed for cluster %d (order %d)",
                    cluster.cluster_id, cluster.order,
                )

    # ------------------------------------------------------------ step 2.5

    def _step2_5_basis_precompute(self, clusters: list[ClusterEntry]) -> None:
        logging.info("=" * 80)
        logging.info(
            "Step 2.5: Orbit-basis precompute for streaming-symmetry (%d clusters)",
            len(clusters),
        )
        logging.info("=" * 80)
        tasks = [
            (self.geometry, self.args, c.cluster_id, c.order, self._ham_subdir_for(c))
            for c in clusters
        ]
        if getattr(self.args, "parallel", False):
            # Spawn + per-worker BLAS/OMP thread budgeting, mirroring the
            # ED stage. Default-fork Pool would inherit the parent's
            # OMP_NUM_THREADS in every worker, leading to
            # num_cores * num_cores threads thrashing the CPU during the
            # symmetry orbit precompute (which itself calls into qed
            # internals that link OpenMP/BLAS).
            total_cores = int(getattr(self.args, "num_cores", 1) or 1)
            workers = max(1, min(total_cores, len(tasks)))
            omp_threads = max(1, total_cores // workers)
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(
                processes=workers,
                initializer=_ed_pool_initializer,
                initargs=(omp_threads,),
            ) as pool:
                results = pool.map(_basis_worker, tasks)
        else:
            results = [_basis_worker(t) for t in tasks]
        n_ok = sum(results)
        logging.info("Basis precompute: %d / %d clusters succeeded", n_ok, len(tasks))

    # ------------------------------------------------------------ step 3

    def _step3_ed(self, clusters: list[ClusterEntry]) -> tuple[int, int]:
        logging.info("=" * 80)
        logging.info(
            "Step 3: Full dense exact diagonalization in-process "
            "(symmetry-adapted; pipeline=%s)", self.pipeline.name,
        )
        logging.info("=" * 80)

        jobs: list[tuple[ClusterEntry, _EDPayload]] = []
        for cluster in clusters:
            ham_subdir = self._ham_subdir_for(cluster)
            ed_subdir = self._ed_subdir_for(cluster)
            os.makedirs(os.path.join(ed_subdir, "output"), exist_ok=True)
            if not os.path.exists(ham_subdir):
                logging.warning("Hamiltonian dir missing: %s", ham_subdir)
                continue
            num_sites = count_sites_in_info_file(ham_subdir)
            if num_sites is None:
                logging.warning("Could not determine site count for %s", ham_subdir)
                continue
            options = self.pipeline.make_ed_options(self.args, num_sites)
            if not can_run_in_process(options.method):
                logging.error(
                    "Method '%s' is not supported by the in-process qed "
                    "backend (cluster %d, %d sites). MPI-only methods "
                    "(SCALAPACK*, mTPQ_MPI) require an external MPI "
                    "launcher; pick a non-MPI method.",
                    options.method, cluster.cluster_id, num_sites,
                )
                continue
            payload = _EDPayload(
                ham_subdir=ham_subdir,
                ed_subdir=ed_subdir,
                num_sites=num_sites,
                options=options,
                log_tag=f"{self.pipeline.name}:cluster_{cluster.cluster_id}",
                cache_dir=getattr(self.args, "cache_dir", None) or default_cache_dir(),
                cache_enabled=self.eig_cache.enabled,
                cache_key_extras={
                    "geometry": self.geometry.name,
                    "cluster_file": cluster.path,
                },
            )
            jobs.append((cluster, payload))

        if not jobs:
            raise PointFailed("no cluster could be set up for ED (see the warnings above)")

        n_total = len(jobs)
        n_ok = 0

        # Decide serial vs parallel. The default is serial (back-compat
        # + single shared qed module + CUDA / OpenMP context). Going
        # parallel means a process pool with --num_cores workers, each
        # with reduced BLAS/OMP threads to avoid oversubscription.
        parallel_enabled = bool(getattr(self.args, "parallel", False))
        ed_workers = int(getattr(self.args, "ed_parallel_workers", 0) or 0)
        if parallel_enabled and ed_workers <= 0:
            ed_workers = int(getattr(self.args, "num_cores", 1) or 1)
        ed_workers = max(1, min(ed_workers, n_total))

        use_mpi = bool(getattr(self.args, "mpi", False)) and mpi_available()

        failed_tags: list[str] = []
        if use_mpi:
            # Cost-aware scatter_ed_jobs (mpi_dispatch.py) returns only an
            # aggregate count today -- per-cluster failure tags aren't
            # tracked across ranks. The require-complete gate below still
            # catches an incomplete sum, just without naming the culprits.
            n_ok = self._run_ed_mpi(jobs)
        elif not parallel_enabled or ed_workers == 1:
            n_ok, failed_tags = self._run_ed_serial(jobs)
        else:
            n_ok, failed_tags = self._run_ed_parallel(jobs, ed_workers)

        logging.info("ED: %d / %d clusters succeeded", n_ok, n_total)
        self.eig_cache.log_summary("eig-cache")
        self.subcluster_cache.log_summary("subcluster-cache")

        if n_ok < n_total and not bool(getattr(self.args, "allow_incomplete_ed", False)):
            if failed_tags:
                logging.error(
                    "ED step incomplete (%d / %d clusters failed): %s",
                    n_total - n_ok, n_total, ", ".join(failed_tags),
                )
            else:
                logging.error(
                    "ED step incomplete (%d / %d clusters failed); see ED "
                    "worker errors above for details.",
                    n_total - n_ok, n_total,
                )
            raise PointFailed(
                f"ED incomplete ({n_total - n_ok} of {n_total} clusters failed); a partial "
                f"order-{self.args.max_order} sum would silently look complete. Pass "
                "--allow_incomplete_ed to proceed anyway (e.g. for exploratory runs)")
        return n_ok, n_total

    # ---- serial / parallel ED dispatch helpers ----

    def _run_ed_serial(
        self, jobs: list[tuple[ClusterEntry, _EDPayload]]
    ) -> tuple[int, list[str]]:
        try:
            from tqdm import tqdm
            iterable = tqdm(jobs, desc="ED in-process")
        except ImportError:
            iterable = jobs
        n_ok = 0
        failed_tags: list[str] = []
        for _cluster, payload in iterable:
            ok = run_ed_in_process(
                payload.ham_subdir, payload.ed_subdir, payload.num_sites,
                payload.options, log_tag=payload.log_tag,
                cache=self.eig_cache,
                cache_key_extras=payload.cache_key_extras,
            )
            if ok:
                n_ok += 1
            else:
                failed_tags.append(payload.log_tag)
        return n_ok, failed_tags

    def _run_ed_parallel(
        self,
        jobs: list[tuple[ClusterEntry, _EDPayload]],
        ed_workers: int,
    ) -> tuple[int, list[str]]:
        # GPU oversubscription guard: N spawn workers x 1 GPU = N CUDA
        # contexts fighting for the same device memory -- OOM/context
        # thrash on exactly the biggest clusters. Serialize unless the
        # user explicitly claims multiple GPUs / MPS via env override.
        device = str(getattr(self.args, "device", "cpu")).lower()
        if device == "gpu" and ed_workers > 1 \
                and os.environ.get("QED_NLCE_GPU_PARALLEL") != "1":
            logging.warning(
                "--device gpu with %d parallel workers would create %d "
                "competing CUDA contexts on one GPU; forcing 1 worker. "
                "Set QED_NLCE_GPU_PARALLEL=1 to override (multi-GPU/MPS).",
                ed_workers, ed_workers,
            )
            ed_workers = 1

        # Pick BLAS/OMP threads-per-worker so total threads ~= num_cores.
        total_cores = int(getattr(self.args, "num_cores", 1) or 1)
        omp_threads = max(1, total_cores // ed_workers)
        logging.info(
            "Parallel ED: %d workers x %d BLAS/OMP threads each "
            "(%d clusters total)",
            ed_workers, omp_threads, len(jobs),
        )

        # Largest-first submission: with unordered completion, scheduling
        # the most expensive cluster last would extend the wall clock by
        # its full runtime; front-loading it overlaps it with the swarm
        # of small clusters.
        payloads = sorted(
            (p for (_c, p) in jobs), key=lambda p: -p.num_sites,
        )

        try:
            from tqdm import tqdm
            pbar = tqdm(total=len(jobs), desc="ED parallel")
        except ImportError:
            pbar = None

        # ProcessPoolExecutor over a spawn context (fresh OMP/MKL/CUDA
        # state per worker, workers persist across tasks). Unlike
        # multiprocessing.Pool, a worker that dies abruptly (native
        # segfault in the C++ solver, OOM-kill) raises
        # BrokenProcessPool here instead of hanging imap_unordered
        # forever -- essential for unattended multi-day runs.
        import concurrent.futures as cf

        ctx = multiprocessing.get_context("spawn")
        n_ok = 0
        failed_tags: list[str] = []
        completed_tags: set[str] = set()
        try:
            with cf.ProcessPoolExecutor(
                max_workers=ed_workers,
                mp_context=ctx,
                initializer=_ed_pool_initializer,
                initargs=(omp_threads,),
            ) as pool:
                fut_to_tag = {
                    pool.submit(_ed_worker, p): p.log_tag for p in payloads
                }
                for fut in cf.as_completed(fut_to_tag):
                    try:
                        tag, ok, err = fut.result()
                    except cf.process.BrokenProcessPool:
                        raise
                    except Exception as exc:  # worker-side pickling etc.
                        tag, ok, err = fut_to_tag[fut], False, str(exc)
                    completed_tags.add(tag)
                    if ok:
                        n_ok += 1
                    else:
                        failed_tags.append(tag)
                        logging.error(
                            "ED worker %s failed%s",
                            tag, f": {err}" if err else "",
                        )
                    if pbar is not None:
                        pbar.update(1)
        except cf.process.BrokenProcessPool:
            logging.error(
                "A parallel ED worker process died abruptly (native crash "
                "or OOM kill). Completed clusters are preserved on disk; "
                "rerun to resume via the eigenvalue cache. Marking all "
                "unfinished clusters as failed."
            )
            for p in payloads:
                if p.log_tag not in completed_tags:
                    failed_tags.append(p.log_tag)
        finally:
            if pbar is not None:
                pbar.close()
        return n_ok, failed_tags

    def _run_ed_mpi(self, jobs: list[tuple[ClusterEntry, _EDPayload]]) -> int:
        """Distribute ED jobs across MPI ranks with cost-aware scheduling."""
        payloads = [p for (_c, p) in jobs]

        def _run_one(payload: _EDPayload) -> bool:
            cache = EigenvalueCache(
                payload.cache_dir or default_cache_dir(),
                enabled=payload.cache_enabled,
            )
            return bool(run_ed_in_process(
                payload.ham_subdir, payload.ed_subdir,
                payload.num_sites, payload.options,
                log_tag=payload.log_tag,
                cache=cache, cache_key_extras=payload.cache_key_extras,
            ))

        return scatter_ed_jobs(payloads, _run_one)

    # ------------------------------------------------------------ step 4

    def _step4_summation(self) -> dict:
        logging.info("Step 4: NLCE summation (pipeline=%s)", self.pipeline.name)
        order_cutoff = getattr(self.args, "order_cutoff", None) or self.args.max_order
        # The kernels print load-bearing diagnostics (OFTLM cancellation warnings, temperature-grid
        # clamps, SKIPPED clusters): capture them into nlce.log.
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                data = self.pipeline.summarize(
                    self.args,
                    cluster_info_dir=self.cluster_info_dir,
                    ed_dir=self.ed_dir,
                    order_cutoff=order_cutoff,
                )
        finally:
            n_warn = 0
            for line in buf.getvalue().splitlines():
                if not line.strip():
                    continue
                upper = line.upper()
                if "WARNING" in upper or "SKIPPED" in upper:
                    logging.warning("summation: %s", line.rstrip())
                    n_warn += 1
                else:
                    logging.info("summation: %s", line.rstrip())
        logging.info("NLCE summation completed (%d warnings).", n_warn)
        return data


def _short(params: dict, limit: int = 240) -> str:
    """A point's model parameters on one line, for the log."""
    s = ", ".join(f"{k}={v}" for k, v in params.items())
    return s if len(s) <= limit else s[:limit] + " ..."


def _reason(exc: BaseException) -> str:
    logging.debug("point failure", exc_info=exc)
    if isinstance(exc, PointFailed):
        return str(exc)
    import traceback
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-3:]).strip()
    logging.error("%s", tb)
    return f"{type(exc).__name__}: {exc}"
