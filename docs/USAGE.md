# QED_NLCE — Usage Guide

A practical guide to running the self-contained, symmetry-adapted full
dense exact-diagonalization NLCE workflow.

---

## 1. The pipeline

There is one pipeline: **`full_ed`**. It diagonalizes every cluster
Hamiltonian exactly with LAPACK (`scipy.linalg.eigh`), after blocking
the Hilbert space by every symmetry the Hamiltonian admits. The full
eigenvalue spectrum is noise-free, so per-cluster thermodynamics enter
the NLCE sum exactly.

```bash
qed-nlce --geometry triangular_triangle --pipeline full_ed --max_order 8 \
         --J1 1.0 --thermo --temp_min 0.1 --temp_max 10 --temp_bins 100 \
         --base_dir output/tri_full_o8
```

---

## 2. Geometries and their parameters

| Geometry | Key flags |
| --- | --- |
| `pyrochlore` | `--Jxx --Jyy --Jzz --h --field_dir --dJ_{zz,pm,pmpm}_{apex,kag} --hQ --dipole_octupole --observables` |
| `triangular_triangle` | `--J1 --J2 --Jz_ratio --h --field_dir --model {xxz_j1j2,kitaev,anisotropic}` plus `--Jzz --Jpm --Jpmpm --Jzpm --Gamma --Gamma_prime --g_ab --g_c` |

The triangular lattice runs **only** through `triangular_triangle` (triangle-based
expansion: order = number of triangles; order 2 = two triangles), whose properties
are normalized **per site**. The site-based expansion is retired from the runtime
(it converges poorly on a frustrated lattice) and is kept only as an independent
correctness oracle.

### Pyrochlore (tetrahedron expansion)

Order = number of tetrahedra; **order 0 = single sites** (one cluster per sublattice class), so
every partial sum counts each site term once. Clusters are enumerated on the infinite lattice
(no periodic cell, no wrap-around) and their Hamiltonians contain only the bonds of their own
tetrahedra. Deduplication follows the Hamiltonian
(`qed_nlce.hamiltonians.pyrochlore.dedup_plan`): topology only for XXZ in zero field;
sublattice-coloured otherwise (a field, `Jxx != Jyy`, bond-class or Q terms, sublattice-dependent
observables), with clusters merged when their colourings differ by a sublattice permutation that
is an exact symmetry (in a [111] field: the six permutations of the kagome sublattices 1, 2, 3).

Model and conventions (all couplings and `h` in kelvin):

    H = sum_<ij> [ Jzz Sz Sz - Jpm (S+S- + S-S+) + Jpmpm (g_ij S-S- + conj(g_ij) S+S+) ]
        - h sum_i (n . z_i) Sz_i          Jpm = -(Jxx + Jyy)/4,  Jpmpm = (Jxx - Jyy)/4

with `h = g_z mu_B B / k_B`; the phases `g_ij` are those of QED_Spin's
`pyrochlore_non_kramers` (Classical_MCMC_Spin uses the complex conjugate: `S^y_MC = -S^y`).

Observables (`--observables a,b,...`, summed per site alongside E, C, S, F):
`magnetization` (`sum_i (n.z_i) Sz_i = -dH/dh`; moment per ion = `g_z` times it, in mu_B),
`m_apex`, `m_kag`, `Q` (`(2Sx1-Sx2-Sx3)/sqrt3 - (Sy2-Sy3)`), and the bond classes
`zz_apex ... pmpm_kag` (`dH/dJ`, so their averages are `dF/dJ`; `bond_classes` selects all six).
They are computed per cluster from the eigenpairs (`qed.thermal(method="exact")`) and stored as
P(T) curves.

```bash
qed-nlce --geometry pyrochlore --pipeline full_ed --max_order 4 \
         --Jxx -0.4 --Jyy -1.0 --Jzz 1.3 --h 0.8 --observables magnetization,bond_classes \
         --temp_min 0.1 --temp_max 50 --temp_bins 80 --base_dir output/pyro_o4
```

**Random transverse field** (quenched disorder, off unless `--rtf_dist` is given): every site
gets `- Delta_i (cos phi_i Sx_i + sin phi_i Sy_i)` with `Delta_i >= 0` independent from site to
site (`Delta` is the full splitting of the doublet, the coefficient of `Sx`, not of `sigma^x`),
e.g. the strain splitting of non-Kramers doublets (Benton, PRL 121, 037203 (2018)).

| Option | Meaning |
|---|---|
| `--rtf_dist` | `half_lorentzian` `2W/[pi(D^2+W^2)]` (needs `--rtf_cutoff`), `gaussian` (centre `--rtf_center` >= 0, sd `W`), `lognormal` (median `--rtf_center`, sd of `ln D` = `W`), `delta` (`D = --rtf_center`) |
| `--rtf_width W`, `--rtf_center`, `--rtf_cutoff` | kelvin; the distribution is renormalised on `[0, cutoff]` |
| `--rtf_phase` | `random` (uniform `phi_i`, default) or `fixed` (`phi_i = 0`). With `Jxx = Jyy = 0` the phase drops out of the spectrum and of every Sz observable; `fixed` is then faster (real matrices) |
| `--rtf_samples N`, `--seed` | realizations per cluster; cluster `c` of order `o` draws from the stream `(seed, o, c)`, from the inverse distribution of shared uniforms, so runs at other fields or widths reuse the same realizations |

Each cluster's E, C, S, F and observables are averaged over its realizations (one exact solve each,
no spatial symmetry left) before the subtraction, and stored as P(T) curves with their standard
errors (`/eigendata` attribute `method = DISORDER_AVG`). The summation propagates them exactly
(every partial sum is a fixed linear combination of the cluster averages): `nlc_<prop>.txt` gets
a `Std_Error` column and `nlc_partial_sums_<prop>_stderr.txt` the error of every order. Cost:
`samples` dense solves of dimension `2^N` per cluster; order 4 (13 sites) is the practical limit.
Measured on 16 cores (AMD EPYC Turin, T2 with AOCL), per realization of one 13-site cluster: ~1 min
with `fixed` phase and no observables, ~1.5 min with seven observables, 5-7 min with `random`
phase (complex matrices). Clusters of up to 10 sites take about a second or less. Because every
cluster draws its own realizations, the subtraction adds up the sampling noise of all of them:
check `nlc_partial_sums_<prop>_stderr.txt` and the "noise-dominated" warnings in `summation.log`
before reading an order's increment.

```bash
qed-nlce --geometry pyrochlore --pipeline full_ed --max_order 3 --Jzz 1.0 --Jxx 0 --Jyy 0 \
         --h 2.0 --rtf_dist half_lorentzian --rtf_width 1.5 --rtf_cutoff 20 --rtf_phase fixed \
         --rtf_samples 500 --seed 1 --observables magnetization --base_dir output/pyro_rtf_o3
```

Example (anisotropic triangular model):

```bash
qed-nlce --geometry triangular_triangle --pipeline full_ed --max_order 7 \
         --model anisotropic --Jzz 1.0 --Jpm 0.1 --Jpmpm 0.05 --Jzpm 0.0 \
         --thermo --base_dir output/tri_aniso_o7
```

### Any lattice from a model file (`--model`)

`qed-nlce --model FILE --expansion EXP --max_order N` expands any spin-1/2 lattice model written in the
`spin_model/1` lattice form: a unit cell (primitive vectors in 1, 2 or 3 dimensions, basis sites, optional local
frames), bond types (pairs of basis sites with a cell displacement, or neighbour shells), plaquette types, and terms
of any kind and range on them (exchange matrices, fields, products of spin operators on any number of sites). The
file's reference reader, the `spin_model` package, must be importable; the file's `cluster` is not used (the
expansion is on the infinite lattice). Without `--geometry`, `--model` names this file (with
`--geometry triangular_triangle` it keeps its old meaning).

| `--expansion` | clusters of order n | Hamiltonian of a cluster | refused |
| --- | --- | --- | --- |
| `site` | n connected sites | every term whose sites all lie in the cluster | nothing (any term) |
| `bond` | n connected two-site bonds; order 0 = single sites | the terms of its bonds, the site terms of its sites | terms on three or more sites |
| `A[,B,...]` (bond or plaquette types of the file) | n connected instances of these types (sharing a site); order 0 = single sites | the terms lying inside one of its instances, the site terms of its sites | terms that lie inside no instance |

Clusters are enumerated on the infinite lattice, one per translation class; two clusters are merged when a
relabelling of sites maps one Hamiltonian onto the other term by term (a nauty certificate), so no symmetry is
assumed. Each cluster is diagonalized completely with QED_Spin (`qed.spectrum`, with the symmetries it finds).
Output in `--base_dir`: `nlce_spin_model.json` (model name, the file's SHA-256 and model hash, the spin_model and
QED_NLCE_Spin commits, the cluster table with lattice constants and subcluster counts, the partial sums, Euler and Wynn
estimates) and `nlc_partial_sums_<prop>.txt` (T, then the per-site sum at each order) for `energy`,
`specific_heat`, `entropy`, `free_energy`. Temperatures and energies are in the file's energy unit, k_B = 1; the
file's constant (per unit cell) is added to E and F.

```bash
qed-nlce --model square_heisenberg.json --expansion site --max_order 12 --workers 8 --base_dir out/sq
qed-nlce --model pyrochlore.json --expansion up,down --max_order 4 --base_dir out/pyro    # tetrahedra
```

The built-in geometries are special cases: `qed_nlce.spinmodel.examples` writes their models as files
(`pyrochlore_document`, `triangular_document`), and `--expansion up,down` (pyrochlore) or `up` (triangular) gives
the same clusters and partial sums as `--geometry pyrochlore` / `triangular_triangle` (tests/test_spin_model_nlce.py,
scripts/validate_spin_model_nlce.py). Unlike `triangular_triangle`, the triangle expansion here refuses a J2 bond,
which lies in no triangle; use `--expansion site` for J1-J2 models. Observables other than E, C, S, F, the cache
and the OFTLM tier are not available on this path yet.

#### Can this code run a model file? (`--support`)

`qed-nlce --model FILE --support [--expansion EXP] [--max_order N]` prints one JSON document in the shared
`support/1` shape and exits 0, without diagonalizing anything. The same answer comes from Python:
`qed_nlce.support(model, expansion=None, max_order=None)`, where `model` is a file path, a JSON string or the
document itself.

```json
{"schema": "support/1", "code": "QED_NLCE_Spin", "version": "0.1.0", "commit": "<git commit>",
 "model_hash": "<spin_model hash of the file>", "spin_model_version": "1.0.0",
 "tasks": {
  "ground_state":   {"can": false, "engine": null, "cost": null, "reasons": ["NLCE gives thermodynamics only"]},
  "spectrum":       {"can": false, "engine": null, "cost": null, "reasons": ["NLCE gives thermodynamics only"]},
  "thermodynamics": {"can": true, "engine": "nlce:site",
                     "cost": {"core_hours": null, "memory_gb": null,
                              "max_order": 3, "clusters": 3, "largest_cluster_sites": 3},
                     "reasons": [], "approximation": "energy, heat capacity, entropy and free energy per site ..."},
  "dynamics":        {"can": false, "...": "..."},
  "quench":          {"can": false, "...": "..."},
  "classical_order": {"can": false, "...": "..."}}}
```

- `tasks` lists six tasks. Only `thermodynamics` can be true: the expansion gives the energy, heat capacity,
  entropy and free energy per site of the infinite lattice. Every other task is refused with the reason
  "NLCE gives thermodynamics only".
- `thermodynamics` is true exactly when `qed-nlce --model FILE --expansion EXP --max_order N` would run. The answer
  reads the file through the same functions as a run, so each refusal of a run becomes its reason, word for word:
  a spin other than 1/2, a file in the explicit form (the expansion needs the lattice form), a term the chosen
  expansion cannot place, an expansion type the file does not declare, a document the `spin_model` reader rejects
  (for example a non-Hermitian Hamiltonian), an unreadable file. A run prints the same sentence after
  `qed-nlce: refused:` and exits with status 2. If QED_Spin does not import in this environment, that is a reason
  too.
- `engine` is `nlce:<expansion>`, the `--expansion` value to run with. Without `--expansion` the answer is for
  `site`, which places every term of any spin-1/2 lattice-form file.
- `cost`, given `--max_order`: `core_hours` and `memory_gb`, the two keys every `support/1` cost carries, both
  null because there is no core-hour or memory estimate; `max_order`; `clusters`, the number of distinct clusters
  a run diagonalizes completely (all orders, single sites included); and `largest_cluster_sites`, the number of
  sites of the largest one (its Hilbert space has 2^n states before symmetry reduction). Without `--max_order`,
  `cost` is null.
- `approximation` says what a "can" gives up: the series is truncated at a finite order and is trustworthy at
  temperatures where successive orders agree.
- `model_hash` is the `spin_model` hash of the file (with its own cluster), null if the reader cannot load it.

```bash
qed-nlce --model square_j1j2.json --support                                 # can it run, with the site expansion?
qed-nlce --model pyrochlore.json --support --expansion up,down --max_order 4  # and how many clusters at order 4
```

---

## 3. Symmetry blocking

The dense solver exhausts every symmetry, in this order; each
reduction provably preserves the full eigenvalue multiset, and the
framework sums the sectors back together so the result equals
brute-force dense ED.

1. **U(1) total-`S^z` sectors** — auto-detected whenever the operator
   conserves `S^z_total` (broken by transverse fields, Kitaev/DM
   terms, `S^±S^±` bonds).
2. **Spatial automorphisms** — the cluster graph's geometric symmetry
   group (respecting complex bond phases) reduced to a maximal abelian
   subgroup, giving momentum/character orbit blocks.
3. **Spin-flip Z2** — auto-detected global-flip invariance (broken by
   a longitudinal field); merges conjugate `S^z` sectors and splits by
   flip parity.
4. **Reality / time-reversal** — blocks with no residual imaginary
   part use the real symmetric LAPACK path.

The largest dense block — the cubic-cost driver — shrinks
dramatically. For the `N = 12` Heisenberg ring it drops from `4096`
to `66`. Benchmark it yourself:

```bash
python scripts/benchmark_symmetry.py --max-n 12
```

Symmetry blocking is always on by default. There is no physical
correctness caveat: every sector is summed back.

---

## 4. Legacy fitter integration

The COBYLA-based fitter
[`qed_nlce/analysis/nlc_fit_triangular.py`](../qed_nlce/analysis/nlc_fit_triangular.py)
builds CLI lines for the
[`qed_nlce/run/nlce_triangular.py`](../qed_nlce/run/nlce_triangular.py)
shim, which drives the `full_ed` pipeline. In your fit config:

```python
fit_config = {
    "fixed_params": {
        "max_order": 7,
        # ...
    },
    "fit_params": {"J1": (0.8, 1.2), "Delta": (0.0, 1.5)},
}
```

---

## 5. HDF5 output schema

Every cluster writes
`<base_dir>/ed_results_order_<O>/cluster_<id>_order_<o>/output/ed_results.h5`:

| Path | Contents |
| --- | --- |
| `/eigendata/eigenvalues` | `(D,)` real, full sorted spectrum |
| `/thermodynamics/temperatures` | `(nT,)` real (with `--thermo`) |
| `/thermodynamics/energy` | `(nT,)` real |
| `/thermodynamics/specific_heat` | `(nT,)` real |
| `/thermodynamics/entropy` | `(nT,)` real |
| `/thermodynamics/free_energy` | `(nT,)` real |
| `/thermodynamics/observables/<name>` | `(nT,)` real, `<O>(T)` (runs with `--observables`) |
| `/thermodynamics/std_error_<prop>`, `.../observables/std_error_<name>` | `(nT,)` real, standard errors (OFTLM, disorder averages) |

The pyrochlore kernel recomputes thermodynamics from `/eigendata/eigenvalues` when the spectrum
is stored, and otherwise reads the `/thermodynamics/*` curves (OFTLM clusters, runs with
observables and disorder averages, which store no spectrum; `/eigendata` attribute `method` is
`OFTLM`, `EXACT_THERMAL` or `DISORDER_AVG`, the last with the attributes `disorder` (JSON) and
`disorder_samples`).

---

## 6. Resummation

`full_ed` accepts `--resummation=<METHOD>`. The two kernels implement
different native subsets:

* `NLC_sum_triangular.py` (triangular geometries):
  `{none, euler, wynn, wynn_multi, brezinski, aitken, pade, entropy_derived}`.
* `NLC_sum.py` (pyrochlore): `auto` (default: Euler when the resummed sequence has at least
  four orders, otherwise the bare highest order), `direct`, `euler`, `wynn`
  (`shanks`/`aitken` = one Wynn cycle). It always writes, per property, the bare partial sums
  of every order (`nlc_partial_sums_<prop>.txt`), the Euler and Wynn curves
  (`nlc_resummation_comparison.txt`) and the trusted-T window
  (`nlc_convergence_summary.txt`: last two bare orders AND Euler vs Wynn agree to 1%).
  Knobs: `--euler_terms` (Euler over the last N orders, default 3), `--wynn_cycles`
  (default 2, i.e. the last 5 partial sums), `--resum_min_order` (default 1: the single-site
  order 0 is summed but not part of the accelerated sequence).

Both kernels share `qed_nlce/core/resummation.py`. The Euler transform there is the (E,1)
transform `sum_p 2^-(p+1) sum_j C(p,j) a_j` of the signed order contributions; versions before
2026-11 used forward differences of the signed contributions instead, which is not a summation
method (see `docs/audit_2026-11.md`).

An alias map inside each kernel normalises cross-kernel names (e.g.
`theta` → `brezinski`, `none` → `direct`).

---

## 7. Parallelism — running many clusters at once

NLCE is embarrassingly parallel across clusters: each ED is
independent and the cluster sum happens only at the end.

### Knobs

| Flag | Effect |
| ---- | ------ |
| `--parallel` | Enable parallelism in cluster-prep / ED steps. |
| `--num_cores N` | Total core budget (default: all logical cores). |
| `--ed_parallel_workers W` | Workers for the ED step. Threads-per-worker auto-pinned to `max(1, num_cores // W)`. |

ED uses the **`spawn`** start method: each worker boots a fresh
interpreter and the pool initializer pins
`OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS =
max(1, num_cores // W)` before scientific libraries are imported, so
`W·T` threads never thrash `num_cores`.

### Rule of thumb

| Scenario | Setting |
| -------- | ------- |
| Many small clusters | `--ed_parallel_workers N` (1 thread/worker, max throughput) |
| Few large clusters dominating wall time | `--ed_parallel_workers small` (more BLAS threads each) |
| Mixed | `--ed_parallel_workers ≈ √N` |

### Cache safety under parallel workers

The on-disk eigenvalue cache is content-addressed (SHA-256 over the
Hamiltonian + ED options) and uses a write-then-`os.replace`
discipline: each worker stages into `<dst>.tmp.<pid>.<rand>` and
atomically renames into place; the meta JSON is written last so the
lookup gate never observes a half-finished entry. It is therefore
safe to point `--cache_dir` at a shared cache from many concurrent
jobs without external locking.

---

## 8. Putting it on a SLURM cluster

One job per field/parameter point, cluster-level parallelism inside
the node; all array tasks share one cache dir on the parallel
filesystem (the atomic-write discipline above makes this safe):

```bash
#SBATCH --array=0-3
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G

FIELDS=(0.0 0.5 1.0 2.0)
H=${FIELDS[$SLURM_ARRAY_TASK_ID]}

qed-nlce \
    --geometry triangular_triangle --pipeline full_ed --max_order 8 \
    --base_dir   $SCRATCH/fit/h_${H}/ \
    --cache_dir  $SCRATCH/qed_nlce_cache/triangular_o8/ \
    --J1 1.0 --h ${H} \
    --thermo --temp_min 0.1 --temp_max 30 --temp_bins 200 \
    --parallel --num_cores 32
```
