# Changelog

## 1.2.0 (2026-12-23)

### Changed requirement

- `qed-nlce --model FILE` and `qed_nlce.support` need QED_Spin 0.8.0 or newer: each cluster's Hamiltonian is read by
  `qed.from_spin_model` instead of the exporter of the `spin_model` package. With an older QED_Spin a run stops with
  that reason, and `--support` gives it as the reason for "cannot". The operators and the results are the same up to
  rounding. `--geometry` runs still need QED_Spin 0.7.0.

## 1.1.1 (2026-12-18)

### Fixed

- `qed_nlce/analysis/nlc_convergence.py` failed at import with matplotlib 3.9 and later (`from matplotlib.cm import get_cmap`, removed there; the name was never used). The import is gone; nothing else changes.

## 1.1.0 (2026-12-18)

No default changes. Unknown `--method` values are refused; one unused script is removed; parallel runs use their stated thread budget, which can move their results in the last bits (below).

### Changed program option

| Program | Option | Change |
|---|---|---|
| `qed-nlce` (both geometries; also through `qed_nlce/run/nlce_triangular.py` and the triangular fit) | `--method` | Refuses a value it does not know. It accepts `FULL` (the default) and `FULL_SYMMETRIZED`, in any letter case, the values earlier runs and scripts use; any other value (for example `LANCZOS`, `FTLM`, `mTPQ`, `FULL_GPU`) stops the run with a usage error (exit 2) that names them. Before, any text was accepted and the run went on with full diagonalization. The option still changes no number; an accepted value keeps the `nlce.h5` point key and the eigenvalue cache key it had in 1.0.0 (`tests/test_method_option.py`). It is listed in `--help` now. `qed_nlce/run/nlce_triangular.py` forwards `--method` unchanged; before, it turned `AUTO`, `KPM_DOS*`, `FTLM*` and `LTLM*` into pipelines removed earlier, so those were refused with an error about `--pipeline`. |

### Fixed

- Parallel workers (`qed-nlce --parallel`, its orbit-basis precompute, and `--model` runs with several workers) now
  run the thread budget they are given, `max(1, num_cores // workers)` BLAS/OpenMP threads each. Up to 1.0.0 the
  pool initializer set `OMP_NUM_THREADS` and the other thread variables inside each worker after numpy, BLAS and
  OpenMP had already loaded and read them, so every worker kept the job's own thread count (for example 8 workers
  with 16 threads each on 16 cores). On such an oversubscribed node the same cluster's eigenvalues could differ in
  their last bit between repeats of one run (2.2e-15 in one eigenvalue, up to 2.2e-12 in the order-4 specific heat of
  a triangular run). Workers now start with the variables in their environment (`qed_nlce.core.workers.spawn_pool`,
  which replaces the two pool initializers). Effect on numbers: a parallel run can change in its last bits where the
  job's thread count (`OMP_NUM_THREADS`; every core when it is unset) differs from `max(1, num_cores // workers)`;
  where the two are equal, nothing changes.

### Removed script

| Removed | Why | Instead |
|---|---|---|
| `qed_nlce/prep/check_system_feasibility.py` | nothing calls it; it read its options by hand (`--help` raised `ValueError`, misspelt options were dropped silently) | `qed-nlce` checks each cluster's largest symmetry block and Sz sector against `--exact_max_block` and `--exact_max_sector` before it solves it (`qed_nlce.core.dense_ed`); to size a cluster, run it |

### Changed scripts

| Script | Change |
|---|---|
| `scripts/audit_2026_11/oftlm_vs_exact.py` | Reads its optional ORDER with argparse: `--help` prints the usage (before: `ValueError`, after creating the output folder). |

`tests/test_script_options.py` runs `--help` of every script in `qed_nlce/` and `scripts/` and refuses options read
from `sys.argv` by hand.

## 1.0.0 (2026-12-17)

First numbered release. Version 1.0.0 follows the removals below, which change the interface.

Removals: code that could not run, old names and options that changed nothing. No default and no computed number
changes; files written by earlier versions (`nlce.h5`, old text trees, the eigenvalue cache) are read as before, and
the point keys of `nlce.h5` are unchanged (every removed `qed-nlce` option is in `results.EXECUTION_ARGS`, which stays).

### Removed modules and documents

| Removed | Why | Instead |
|---|---|---|
| `qed_nlce/analysis/resummation_methods_compare.py` | imported `NLC_sum_ftlm`, deleted in 84e4811; could not be imported | `--resummation` of `qed-nlce`; Euler, Wynn and bare partial sums are stored in every `nlce.h5` |
| `qed_nlce/analysis/compare_nlce_pipelines.py` | printed command lines for scripts deleted in 84e4811 | `README.md`, `docs/USAGE.md` |
| `qed_nlce/analysis/convergence_report.py` | read `_paths.NLC_SUM_FTLM`, removed in 84e4811; failed at start | the stored Euler, Wynn and bare partial sums in `nlce.h5` (`qed_nlce.load`) |
| `qed_nlce/analysis/nlc_fit_ftlm.py` | ran `run/nlce_ftlm.py`, deleted in 84e4811 | `analysis/nlc_fit_bond.py`, `analysis/nlc_fit_triangular.py` |
| `qed_nlce/_common.py` (module `qed_nlce._common`) | re-export shim | import the same names from `qed_nlce.core` |
| `qed_nlce/README.md` | described the `./ED` binary and removed pipelines | `README.md`, `docs/USAGE.md` |

### Removed console script

| Removed | Instead |
|---|---|
| `qed-nlce-convergence-report` | none (it failed at start since 84e4811); see `convergence_report.py` above |

### Removed program options

| Program | Removed options | Instead |
|---|---|---|
| `qed-nlce` | `--no_in_process`, `--in_process`, `--auto_in_process` (accepted and ignored: the ED step always runs in-process) | leave them out; a command line with them now stops with "unrecognized arguments" |
| `qed-nlce --geometry pyrochlore` | `--visualize_clusters` (the pictures were written to the temporary cluster folder, which a run removes) | `python qed_nlce/prep/generate_pyrochlore_clusters.py --max_order N --visualize` |
| `qed_nlce/prep/generate_pyrochlore_clusters.py` | `--legacy_pbc`, `--lattice_size`, `--no_pbc`, `--ycs_details` (the old periodic-lattice enumeration, for comparisons only) | the infinite-lattice enumeration (the default). The periodic-lattice functions (`create_pyrochlore_lattice`, `generate_clusters`, `identify_subclusters`) stay importable; results made before eaeef15 reproduce from their own commit |
| `qed_nlce/run/NLC_sum.py` (script) | `--euler_resum` | `--resummation_method euler` |
| | `--measure_spin`, `--compare_methods`, `--save_comparison`, `--fix_negative_cv` (parsed, changed nothing) | leave them out; for negative C(T) use the trusted-T window the script prints |

### Removed functions, methods and constants

| Removed | Instead |
|---|---|
| `qed_nlce.results.finite_or_none` | none (no caller) |
| `qed_nlce.prep.generate_triangle_nlce_clusters.are_physically_isomorphic` | compare `_canonical_certificate(...)` of the two clusters |
| `qed_nlce.core.io.ClusterEntry.as_tuple()` | `(entry.cluster_id, entry.order, entry.path)` |
| property `qed_nlce.ed.engine.ClusterSymmetry.num_star_perms` | `num_residues` |
| methods `euler_resummation`, `wynn_epsilon`, `apply_resummation` of `qed_nlce.run.NLC_sum.NLCExpansion` | `qed_nlce.core.resummation.euler_sum`, `wynn_epsilon`, `resum`. The triangular kernel's own methods of the same names stay |
| `qed_nlce.hamiltonians.triangular._adjacency` | none (no caller) |
| `qed_nlce.core.cache.CacheStats.as_dict()` | `dataclasses.asdict(stats)` |
| parameter `fix_negative_cv` of `NLC_sum.summarize`, `NLCExpansion.run`, `NLCExpansion.sum_nlc` | leave it out (it only printed a notice) |
| `qed_nlce.geometries._paths.WORKFLOWS_DIR`, `REPO_ROOT` | none (paths of an old repository layout) |
| the unused `basis_cache_dir` computation in `FullEDPipeline.make_ed_options` | none (`EDOptions.basis_cache_dir` stays) |
