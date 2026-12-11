"""Unified NLCE CLI: ``qed-nlce`` or ``python -m qed_nlce`` (``qed_nlce.cli``).

The canonical entry point. Selects one Geometry (``--geometry``) and the pipeline (``full_ed``, the default); the
pair injects its own parameter flags into the parser, then NLCEWorkflow runs every parameter point.

Output: the folder ``--base_dir`` receives exactly two files, ``nlce.h5`` (every point's temperature grid, partial
sums and resummed curves, the run arguments, the cluster list once, the T3 commit and the QED_Spin build) and
``nlce.log``. Read the results with ``qed_nlce.load(path)``. Intermediate files go to a temporary folder that is
removed at the end (kept when a point fails, and named in the log).

Quick examples::

    # Pyrochlore XXZ, max_order=4, one point
    qed-nlce --geometry pyrochlore --max_order 4 --Jxx 0.2 --Jyy 0.2 --Jzz 1 --thermo \
        --base_dir runs/pyro

    # A grid: one run, one row per point (columns = model options); clusters are enumerated once, and a
    # resubmission into the same --base_dir skips the points already in nlce.h5
    qed-nlce --geometry pyrochlore --max_order 4 --thermo --points grid.txt --base_dir runs/grid

    # Triangular triangle-based expansion
    qed-nlce --geometry triangular_triangle --max_order 6 --J1 1 --J2 0.1 --base_dir runs/tri

    # Any spin-1/2 lattice from a spin_model/1 file (qed_nlce.spinmodel)
    qed-nlce --model square_heisenberg.json --expansion site --max_order 10 --base_dir runs/sq

    # List all registered geometries / pipelines
    qed-nlce --list

The full help including the geometry-specific flags needs the geometry::

    qed-nlce --geometry pyrochlore --help
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from typing import Sequence

# Importing the geometry / pipeline subpackages triggers their
# registration side-effects.
from qed_nlce import geometries as _geom_pkg  # noqa: F401
from qed_nlce import pipelines as _pipe_pkg  # noqa: F401
from qed_nlce.core.points import read_table, row_argv
from qed_nlce.core.workflow import Point
from qed_nlce.core import (
    NLCEWorkflow,
    get_geometry,
    get_pipeline,
    list_geometries,
    list_pipelines,
)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments common to every Geometry × Pipeline combination."""
    g = parser.add_argument_group("workflow")
    g.add_argument("--max_order", type=int, required=True,
                   help="Maximum NLCE expansion order")
    g.add_argument("--order_cutoff", type=int, default=None,
                   help="Truncate the NLCE summation at this order (default: --max_order)")
    g.add_argument("--base_dir", type=str, default="./nlce_results",
                   help="Output folder: receives nlce.h5 (results) and nlce.log, nothing else. A rerun "
                        "into the same folder skips the points already complete in nlce.h5")
    g.add_argument("--points", type=str, default=None, metavar="FILE",
                   help="Parameter table: one point per row, whitespace-separated, the first line names "
                        "the columns (model options of the geometry, e.g. 'Jzz Jxx Jyy h'; field_dir as "
                        "'1,1,0'; flags as 1/0). Options not in the table keep their command-line value. "
                        "Clusters are enumerated once per run; every point is one group in nlce.h5")

    # Temperature grid (geometry/pipeline defaults override these on
    # post-parse if the user didn't pass them; see main()).
    g.add_argument("--temp_min", type=float, default=None, help="Min temperature")
    g.add_argument("--temp_max", type=float, default=None, help="Max temperature")
    g.add_argument("--temp_bins", type=int, default=None, help="Temperature bins")
    g.add_argument("--thermo", action="store_true",
                   help="Compute per-cluster thermodynamics (auto-on for FTLM)")

    # Retired: a run keeps no intermediate files, so there is no step to skip. Still parsed, to refuse
    # them with a reason instead of argparse's "unrecognized arguments".
    for flag in RETIRED_SKIP_FLAGS:
        g.add_argument(f"--{flag}", action="store_true", help=argparse.SUPPRESS)

    # Parallelism. Applies to:
    #   * cluster-prep (some geometries),
    #   * basis-precompute (Step 2.5, --streaming-symmetry),
    #   * ED (Step 3) -- multiprocessing.Pool with `spawn` context so
    #     each worker boots with a clean OMP/MKL/CUDA state. BLAS/OMP
    #     thread count per worker is auto-pinned to
    #     max(1, num_cores // ed_parallel_workers) to avoid
    #     thread-explosion oversubscription.
    g.add_argument("--parallel", action="store_true",
                   help="Run cluster-prep / basis-precompute / ED in parallel")
    g.add_argument("--num_cores", type=int, default=multiprocessing.cpu_count(),
                   help="Total core budget for --parallel (default: all)")
    g.add_argument("--ed_parallel_workers", type=int, default=0,
                   help="Override # workers for the parallel ED step "
                        "(default: --num_cores). Threads-per-worker is "
                        "automatically set to num_cores // ed_parallel_workers.")
    g.add_argument("--mpi", action="store_true",
                   help="Distribute ED jobs across MPI ranks (requires mpi4py). "
                        "Run under mpiexec. Steps 1/2/4 execute on rank 0; "
                        "Step 3 is scattered with cost-aware scheduling.")

    # On-disk eigenvalue + subcluster cache. Content-addressed by
    # canonical cluster graph hash + Hamiltonian content hash, so
    # parameter sweeps that hit the same (cluster, Hamiltonian, method)
    # combination skip the ED step entirely.
    g.add_argument("--cache_dir", type=str, default=None,
                   help="Cache root (default: $QED_NLCE_CACHE or ~/.cache/qed_nlce)")
    g.add_argument("--no_cache", action="store_true",
                   help="Disable the on-disk eigenvalue / subcluster cache")

    # Exact-ED backend (qed.spectrum) device + completeness gate.
    g.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu"],
                   help="Device for the qed.spectrum exact ED backend "
                        "(default: cpu)")
    g.add_argument("--allow_incomplete_ed", action="store_true",
                   help="Proceed to NLCE summation even if some clusters' ED "
                        "step failed (default: abort before summation so a "
                        "silently-incomplete high-order sum is never trusted)")

    # Back-compat: legacy subprocess-related flags. Silently accepted
    # but no longer used -- the ED step always runs in-process via
    # `import qed`.
    g.add_argument("--ed_executable", type=str, default=None,
                   help=argparse.SUPPRESS)
    g.add_argument("--no_in_process", action="store_true",
                   help=argparse.SUPPRESS)
    g.add_argument("--in_process", action="store_true",
                   help=argparse.SUPPRESS)
    g.add_argument("--auto_in_process", action="store_true",
                   help=argparse.SUPPRESS)


RETIRED_SKIP_FLAGS = ("skip_cluster_gen", "skip_ham_prep", "skip_ed", "skip_nlc")


def _human(n: int) -> str:
    """Bytes -> a short human string."""
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024.0 or unit == "TB":
            return f"{x:.1f} {unit}" if unit != "B" else f"{int(x)} B"
        x /= 1024.0


def _run_cache_maintenance(args) -> int:
    """``--cache_stats`` / ``--cache_prune`` / ``--cache_clear``.

    The cache is content-addressed and every entry is rebuildable, so
    eviction only ever costs recomputation on the next miss.
    """
    from .core.cache import cache_stats, prune_cache, clear_cache

    root = args.cache_dir

    if args.cache_stats:
        st = cache_stats(root)
        print(f"Cache: {st['cache_dir']}")
        if not st["exists"]:
            print("  (does not exist yet -- nothing cached)")
            return 0
        print(f"  {st['total_entries']} entries, {_human(st['total_bytes'])} total")
        for kind, k in st["by_kind"].items():
            if not k["entries"]:
                continue
            print(f"    {kind:14s} {k['entries']:6d} entries  "
                  f"{_human(k['bytes']):>10s}  "
                  f"oldest {k['oldest_age_days']:.1f}d, "
                  f"newest {k['newest_age_days']:.1f}d")
        return 0

    if args.cache_clear:
        r = clear_cache(root)
        print(f"Cleared {r['entries_removed']} entries "
              f"({_human(r['bytes_removed'])}) from {r['cache_dir']}")
        return 0

    # --cache_prune
    max_bytes = (int(args.cache_max_gb * 1024 ** 3)
                 if args.cache_max_gb is not None else None)
    if (args.cache_max_age_days is None and max_bytes is None
            and args.cache_max_entries is None):
        print("--cache_prune needs --cache_max_age_days, --cache_max_gb "
              "and/or --cache_max_entries; nothing to do.")
        return 2
    r = prune_cache(root, max_age_days=args.cache_max_age_days,
                    max_bytes=max_bytes, max_entries=args.cache_max_entries,
                    dry_run=args.cache_dry_run)
    verb = "Would remove" if r["dry_run"] else "Removed"
    print(f"Cache: {r['cache_dir']}")
    print(f"  {verb} {r['entries_removed']} of {r['entries_before']} entries "
          f"({_human(r['bytes_removed'])})")
    print(f"  {_human(r['bytes_before'])} -> {_human(r['bytes_after'])}")
    if r["errors"]:
        print(f"  {r['errors']} file(s) could not be removed")
    return 0


def _print_listing() -> None:
    """``--list``: enumerate registered geometries and pipelines."""
    print("Registered NLCE geometries:")
    for name in list_geometries():
        geom = get_geometry(name)
        print(f"  {name:24s}  {geom.description}")
    print()
    print("Registered NLCE pipelines:")
    for name in list_pipelines():
        pipe = get_pipeline(name)
        print(f"  {name:24s}  {pipe.description}")


def main(argv: Sequence[str] | None = None) -> int:
    """Top-level CLI entry. Returns process exit code."""
    if argv is None:
        argv = sys.argv[1:]

    # Any lattice from a spin_model/1 file: `--model FILE` (or `--spin_model FILE`) without --geometry.
    # (With --geometry triangular_triangle, --model keeps its old meaning: the triangular model's name.)
    argv = list(argv)
    has_geometry = any(a == "--geometry" or a.startswith("--geometry=") for a in argv)
    if any(a in ("--spin_model", "--model") or a.startswith(("--spin_model=", "--model=")) for a in argv) \
            and not has_geometry:
        from qed_nlce.spinmodel.run import main as spin_model_main
        return spin_model_main(argv)

    # First pass: parse only --list / --geometry / --pipeline so we
    # know which extra arg groups to install.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--list", action="store_true",
                     help="List registered geometries and pipelines and exit")
    pre.add_argument("--geometry", type=str, default=None,
                     choices=list_geometries(),
                     help="Lattice geometry (see --list)")
    pre.add_argument("--pipeline", type=str, default=None,
                     choices=list_pipelines(),
                     help="ED pipeline (see --list)")
    # Cache maintenance. Handled here, before geometry/pipeline become
    # required, so `qed_nlce --cache_stats` works with no other args.
    pre.add_argument("--cache_stats", action="store_true",
                     help="Report cache occupancy and exit")
    pre.add_argument("--cache_prune", action="store_true",
                     help="Evict cache entries by age and/or total size, then exit")
    pre.add_argument("--cache_clear", action="store_true",
                     help="Remove every cache entry and exit")
    pre.add_argument("--cache_max_age_days", type=float, default=None,
                     help="With --cache_prune: drop entries unused for longer than this")
    pre.add_argument("--cache_max_gb", type=float, default=None,
                     help="With --cache_prune: evict coldest-first until under this size")
    pre.add_argument("--cache_max_entries", type=int, default=None,
                     help="With --cache_prune: evict coldest-first until at most this many "
                          "entries remain (bounds INODES; a cluster cache is many small files "
                          "and can exhaust a file quota long before a byte quota)")
    pre.add_argument("--cache_dry_run", action="store_true",
                     help="With --cache_prune: report what would go, delete nothing")
    pre.add_argument("--cache_dir", type=str, default=None,
                     help="Cache root (default: $QED_NLCE_CACHE or ~/.cache/qed_nlce)")
    pre_args, remaining = pre.parse_known_args(argv)

    if pre_args.list:
        _print_listing()
        return 0

    if pre_args.cache_stats or pre_args.cache_prune or pre_args.cache_clear:
        return _run_cache_maintenance(pre_args)

    # Pipeline now defaults to the SOTA ``auto`` hybrid (FULL <= 2**12,
    # KPM-DOS above) when only --geometry was given. Geometry itself
    # is still required (each lattice has its own cluster generator).
    if pre_args.geometry is not None and pre_args.pipeline is None:
        # The only registered pipeline (there is no "auto" pipeline: the old default raised
        # KeyError whenever --pipeline was omitted).
        pre_args.pipeline = "full_ed"

    if pre_args.geometry is None or pre_args.pipeline is None:
        # User wants help, or forgot the required selectors. Build a
        # parser with just the selectors + common args so --help is
        # informative.
        parser = argparse.ArgumentParser(
            prog="qed_nlce",
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument("--list", action="store_true",
                            help="List registered geometries and pipelines and exit")
        parser.add_argument("--geometry", type=str, required=True,
                            choices=list_geometries(),
                            help="Lattice geometry")
        parser.add_argument("--pipeline", type=str, required=True,
                            choices=list_pipelines(),
                            help="ED pipeline")
        _add_common_arguments(parser)
        parser.parse_args(argv)  # will raise / print help and exit
        return 0

    # We have both selectors -> instantiate them, install their args,
    # and parse fully.
    geometry = get_geometry(pre_args.geometry)
    pipeline = get_pipeline(pre_args.pipeline)

    parser = argparse.ArgumentParser(
        prog="qed_nlce",
        description=(
            f"NLCE workflow:  geometry={pre_args.geometry}  "
            f"pipeline={pre_args.pipeline}\n\n{__doc__}"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true",
                        help="List registered geometries and pipelines and exit")
    parser.add_argument("--geometry", type=str, required=True,
                        choices=list_geometries())
    parser.add_argument("--pipeline", type=str, required=True,
                        choices=list_pipelines())

    _add_common_arguments(parser)
    before = {a.dest for a in parser._actions}
    geometry.add_arguments(parser)
    geom_dests = [a.dest for a in parser._actions if a.dest not in before]
    pipeline.add_arguments(parser)

    args = parser.parse_args(argv)
    for flag in RETIRED_SKIP_FLAGS:
        if getattr(args, flag, False):
            parser.error(f"--{flag} is retired: a run keeps no intermediate files (each point is one group "
                         "of nlce.h5), and a rerun into the same --base_dir skips the points already there")

    def finalize(ns: argparse.Namespace) -> None:
        # Allow the geometry to adjust defaults that depend on pipeline arg groups
        # being fully registered (e.g. energy_unit for meV-coupled geometries).
        geometry.finalize_args(ns)
        # Apply geometry-default temperature grid if user didn't override.
        if ns.temp_min is None:
            ns.temp_min = geometry.default_temp_min
        if ns.temp_max is None:
            ns.temp_max = geometry.default_temp_max
        if ns.temp_bins is None:
            ns.temp_bins = geometry.default_temp_bins
        # Pipeline auto-thermo: FTLM always wants thermo.
        if pipeline.needs_thermo(ns):
            ns.thermo = True
        # Stash geometry name on args so pipelines can read it (used by
        # the FullED summation dispatch).
        ns.geometry = pre_args.geometry

    points = []
    if args.points:
        try:
            header, rows = read_table(args.points)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        for r, cells in enumerate(rows, 1):
            try:
                ns = parser.parse_args(argv + row_argv(parser, header, cells, set(geom_dests)))
                finalize(ns)
            except ValueError as exc:
                parser.error(f"{args.points}, point {r}: {exc}")
            points.append(Point(r, {d: getattr(ns, d) for d in geom_dests}, ns))
    else:
        try:
            finalize(args)
        except ValueError as exc:
            parser.error(str(exc))
        points.append(Point(0, {d: getattr(args, d) for d in geom_dests}, args))

    workflow = NLCEWorkflow(geometry, pipeline, args, points=points)
    return workflow.run()


if __name__ == "__main__":
    sys.exit(main())
