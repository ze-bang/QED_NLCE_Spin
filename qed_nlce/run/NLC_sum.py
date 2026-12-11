#!/usr/bin/env python3
"""NLCE summation kernel (pyrochlore geometry; any cluster set in the ``cluster_*_order_*.dat`` +
``subclusters_info.txt`` format).

For every cluster c the property P(c) comes either from its full eigenvalue spectrum
(``/eigendata/eigenvalues`` in ``ed_results.h5``) or from per-temperature curves
(``/thermodynamics/*``, written by the OFTLM tier and by the exact thermal tier that also
evaluates observables). The weights follow ``W(c) = P(c) - sum_s Y_cs W(s)`` in dependency order,
and the per-site result to order n is ``S_n = sum_{order(c) <= n} L(c) W(c)``.

Properties: ``energy``, ``specific_heat``, ``entropy``, ``free_energy`` and every observable
listed with ``--observables`` (stored per cluster under ``/thermodynamics/observables/<name>``).

Standard errors. Clusters with per-temperature ``std_error_*`` curves carry independent noise.
For disorder averages (``method = DISORDER_AVG``, :mod:`qed_nlce.ed.disorder`) every partial sum,
and the Euler estimate, is a fixed linear combination ``sum_d a_d P(d)`` of the clusters' averages,
so its variance ``sum_d a_d^2 sigma_d^2`` is computed exactly; ``nlc_partial_sums_<prop>_stderr.txt``
holds the standard error of every partial sum (Wynn, being nonlinear, is given that of the last
bare sum). For OFTLM results the older estimate is kept: each weight's variance is its own plus
``Y_cs^2`` times its subclusters', and the sum adds ``L(c)^2`` times these (covariances between
weights neglected).

Order 0 (single sites) is part of the expansion when the cluster set has it; partial sums run
from the lowest order present. Resummation (:mod:`qed_nlce.core.resummation`) acts on the partial
sums from ``--resum_min_order`` (default 1) on. Outputs per property ``nlc_<prop>.txt``
(T, value[, stochastic std error]), ``nlc_partial_sums_<prop>.txt`` (T, S_n for every order),
plus ``nlc_resummation_comparison.txt`` and ``nlc_convergence_summary.txt``.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

try:
    import h5py
    HAS_H5PY = True
except ImportError:  # pragma: no cover
    HAS_H5PY = False

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.abspath(os.path.join(_HERE, "..", "..")) not in sys.path:
    sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from qed_nlce.core.resummation import (euler_sum, partial_sums_from_orders,  # noqa: E402
                                       resum, wynn_epsilon)

R_GAS = 6.02214076e23 * 1.380649e-23          # J / (mol K)
KB_MEV = 8.617333262e-2                         # meV / K
BASE_PROPS = ("energy", "specific_heat", "entropy", "free_energy")
# Properties that carry an energy unit (scaled by 1/kB for energy_unit=meV, by R for SI).
_ENERGY_LIKE = {"energy", "free_energy"}
_SI_SCALED = {"energy", "free_energy", "specific_heat", "entropy"}
_RESUM_ALIAS = {
    "robust": "auto", "none": "direct", "bare": "direct",
    "wynn_multi": "wynn", "theta": "wynn", "brezinski": "wynn", "entropy_derived": "euler",
    "pade": "euler",
}


def _parse_cluster_file(file_path):
    """Parse one cluster header. Returns a dict or None."""
    match = re.search(r"cluster_(\d+)_order_(\d+)", os.path.basename(file_path))
    if not match:
        return None
    cluster_id, order = int(match.group(1)), int(match.group(2))
    multiplicity = num_vertices = None
    try:
        with open(file_path, "r") as f:
            for line in f:
                if line.startswith("# Multiplicity:"):
                    txt = line.split(":", 1)[1].strip()
                    if "=" in txt:
                        txt = txt.split("=", 1)[1].strip()
                    if "/" in txt:
                        a, b = txt.split("/", 1)
                        multiplicity = float(a) / float(b)
                    else:
                        multiplicity = float(txt)
                elif line.startswith("# Number of vertices:"):
                    num_vertices = int(line.split(":")[1].strip())
                if multiplicity is not None and num_vertices is not None:
                    break
    except OSError:
        return None
    if multiplicity is None or num_vertices is None:
        return None
    return {"cluster_id": cluster_id, "order": order, "multiplicity": multiplicity,
            "num_vertices": num_vertices, "file_path": file_path}


def spectrum_thermodynamics(eigenvalues, T, *, e_scale=1.0):
    """E, C, S, F (cluster totals, k_B = 1) from a complete spectrum on the grid ``T``.

    Degenerate levels are merged (exact up to 1e-11 of the spectral width), the Boltzmann sums are
    taken relative to the ground state (no overflow at any T, S -> ln g at T -> 0 for a g-fold
    ground state) and the variance is computed about the mean (two-pass), so C T^2 keeps full
    precision at high T. Memory is bounded by chunking over temperatures."""
    ev = np.sort(np.asarray(eigenvalues, dtype=np.float64)) * float(e_scale)
    if ev.size == 0:
        raise ValueError("empty spectrum")
    E0 = ev[0]
    x = ev - E0
    tol = 1e-11 * max(1.0, float(x[-1]))
    starts = np.r_[0, np.flatnonzero(np.diff(x) > tol) + 1]
    counts = np.diff(np.r_[starts, x.size]).astype(np.float64)
    levels = np.add.reduceat(x, starts) / counts
    T = np.asarray(T, dtype=np.float64)
    n = T.size
    m1 = np.empty(n); var = np.empty(n); lnZ = np.empty(n)
    step = max(1, int(2e7 // max(1, levels.size)))
    for a in range(0, n, step):
        t = T[a:a + step][:, None]
        w = counts[None, :] * np.exp(-levels[None, :] / t)
        Z = w.sum(axis=1)
        mu = (w @ levels) / Z
        var[a:a + step] = (w * (levels[None, :] - mu[:, None]) ** 2).sum(axis=1) / Z
        m1[a:a + step] = mu
        lnZ[a:a + step] = np.log(Z)
    energy = E0 + m1
    C = var / T ** 2
    S = lnZ + m1 / T
    F = E0 - T * lnZ
    return {"energy": energy, "specific_heat": C, "entropy": S, "free_energy": F}


class NLCExpansion:
    def __init__(self, cluster_dir, eigenvalue_dir, temp_min, temp_max, num_temps,
                 measure_spin=False, SI_units=False, energy_unit="dimensionless",
                 observables=()):
        """``energy_unit``: unit of the ED energies relative to the (Kelvin) temperature grid.
        ``dimensionless`` / ``K``: k_B = 1, no conversion. ``meV``: every energy is multiplied
        by 1/k_B = 11.6045 K/meV (stored P(T) grids rescaled likewise)."""
        self.cluster_dir = cluster_dir
        self.eigenvalue_dir = eigenvalue_dir
        self.SI = bool(SI_units)
        if energy_unit not in ("dimensionless", "K", "meV"):
            raise ValueError(f"energy_unit must be dimensionless/K/meV, got {energy_unit!r}")
        self.energy_unit = energy_unit
        self.e_scale = (1.0 / KB_MEV) if energy_unit == "meV" else 1.0
        if measure_spin:
            print("WARNING: --measure_spin is obsolete (no ED tier writes spin expectation files); "
                  "use --observables magnetization,... instead. Ignored.")
        self.measure_spin = False
        self.observables = tuple(o for o in observables if o)
        self.properties = BASE_PROPS + self.observables
        self.temp_values = np.logspace(np.log10(temp_min), np.log10(temp_max), int(num_temps))
        self.clusters = {}
        self.weights = {}
        self.weight_errs2 = {}
        self.valid_weights = set()

    # ------------------------------------------------------------------ input

    def read_clusters(self):
        for p in glob.glob(os.path.join(self.cluster_dir, "cluster_*_order_*.dat")):
            parsed = _parse_cluster_file(p)
            if parsed is None:
                continue
            self.clusters[parsed["cluster_id"]] = {
                "order": parsed["order"], "multiplicity": parsed["multiplicity"],
                "num_vertices": parsed["num_vertices"], "file_path": parsed["file_path"],
                "eigenvalues": None,
            }

    def read_eigenvalues(self):
        """Read every cluster's ``ed_results.h5`` (spectrum, or P(T) curves + observables)."""
        if not HAS_H5PY:
            raise RuntimeError("h5py is required to read ed_results.h5")
        for cid, info in self.clusters.items():
            base = os.path.join(self.eigenvalue_dir, f"cluster_{cid}_order_{info['order']}", "output")
            h5_file = os.path.join(base, "ed_results.h5")
            if not os.path.exists(h5_file):
                txt = os.path.join(base, "eigenvalues.txt")
                if os.path.exists(txt):
                    info["eigenvalues"] = np.loadtxt(txt, ndmin=1)
                else:
                    print(f"Warning: no ED data for cluster {cid}")
                continue
            with h5py.File(h5_file, "r") as f:
                if "/eigendata/eigenvalues" in f and len(f["/eigendata/eigenvalues"]) > 0:
                    info["eigenvalues"] = np.array(f["/eigendata/eigenvalues"][:])
                if "/thermodynamics/temperatures" in f:
                    tg = f["/thermodynamics"]
                    pt = {k: np.array(tg[k][:]) for k in
                          ("temperatures", "energy", "specific_heat", "entropy") if k in tg}
                    if "free_energy" in tg:
                        pt["free_energy"] = np.array(tg["free_energy"][:])
                    for k in tg.keys():
                        if k.startswith("std_error_"):
                            pt[k] = np.array(tg[k][:])
                    if "observables" in tg:
                        for name in tg["observables"].keys():
                            pt["obs:" + name] = np.array(tg["observables"][name][:])
                            ek = f"std_error_{name}"
                            if ek in tg["observables"]:
                                pt["std_error_obs:" + name] = np.array(tg["observables"][ek][:])
                    info["thermo_pt"] = pt
                method = f["/eigendata"].attrs.get("method", b"") if "/eigendata" in f else b""
                if isinstance(method, bytes):
                    method = method.decode()
                info["is_stochastic"] = str(method).upper() == "OFTLM"
                info["disorder_avg"] = str(method).upper() == "DISORDER_AVG"

    def read_subcluster_info(self):
        self.subcluster_info = {}
        path = os.path.join(self.cluster_dir, "subclusters_info.txt")
        if not os.path.exists(path):
            print(f"Warning: subcluster info file not found at {path}")
            return
        current = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("Cluster"):
                    m = re.match(r"Cluster (\d+) \(Order (\d+)", line)
                    if m:
                        current = int(m.group(1))
                        self.subcluster_info[current] = {"subclusters": {}}
                elif "Subclusters:" in line and current is not None:
                    for sid, y in re.findall(r"\((\d+),\s*(\d+)\)", line.split("Subclusters:")[-1]):
                        self.subcluster_info[current]["subclusters"][int(sid)] = int(y)

    def get_subclusters(self, cluster_id):
        if not getattr(self, "subcluster_info", None):
            raise RuntimeError(
                "Subcluster information is unavailable: generate 'subclusters_info.txt' in "
                f"'{self.cluster_dir}' before summing (Y_cs cannot be guessed).")
        if cluster_id in self.subcluster_info:
            return self.subcluster_info[cluster_id]["subclusters"]
        if self.clusters[cluster_id]["order"] <= 1:
            return {}
        raise RuntimeError(f"Cluster {cluster_id} is missing from subclusters_info.txt; regenerate it.")

    def _topological_sort_clusters(self):
        import heapq
        deps = {cid: set(self.get_subclusters(cid)) for cid in self.clusters}
        dependents = {cid: [] for cid in self.clusters}
        for cid, ds in deps.items():
            for s in ds:
                if s in dependents:
                    dependents[s].append(cid)
        indeg = {cid: len(d) for cid, d in deps.items()}
        heap = [(self.clusters[c]["order"], c) for c, d in indeg.items() if d == 0]
        heapq.heapify(heap)
        out = []
        while heap:
            o, c = heapq.heappop(heap)
            out.append((c, o))
            for d in dependents[c]:
                indeg[d] -= 1
                if indeg[d] == 0:
                    heapq.heappush(heap, (self.clusters[d]["order"], d))
        if len(out) != len(self.clusters):
            done = {c for c, _ in out}
            missing = sorted(set(self.clusters) - done)
            dangling = sorted({s for c in missing for s in deps[c] if s not in self.clusters})
            print(f"WARNING: {len(missing)} clusters have unsatisfiable dependencies "
                  f"(subclusters absent from the cluster set: {dangling}); their weights are SKIPPED "
                  "and the sum is incomplete. Regenerate the cluster directory.")
            for c in sorted(missing, key=lambda c: (self.clusters[c]["order"], c)):
                out.append((c, self.clusters[c]["order"]))
        return out

    # --------------------------------------------------------------- per cluster

    def calculate_thermodynamic_quantities(self, eigenvalues):
        """E, C, S, F of one spectrum on ``temp_values`` (energy_unit / SI applied)."""
        out = spectrum_thermodynamics(eigenvalues, self.temp_values, e_scale=self.e_scale)
        if self.SI:
            for k in _SI_SCALED:
                out[k] = out[k] * R_GAS
        return out

    def _interp_pt(self, cid, y):
        pt = self.clusters[cid]["thermo_pt"]
        Tc = np.asarray(pt["temperatures"], dtype=float) * self.e_scale
        order = np.argsort(Tc)
        Tc = Tc[order]
        if np.array_equal(Tc, self.temp_values):
            return np.asarray(y, dtype=float)[order]
        lo, hi = Tc[0], Tc[-1]
        if self.temp_values.min() < lo * (1 - 1e-9) or self.temp_values.max() > hi * (1 + 1e-9):
            print(f"  WARNING: cluster {cid}: summation grid [{self.temp_values.min():.4g}, "
                  f"{self.temp_values.max():.4g}] exceeds the stored P(T) grid [{lo:.4g}, {hi:.4g}];"
                  " values outside are CLAMPED and wrong. Rerun ED with a matching grid.")
        # log-T interpolation (both grids are log spaced)
        return np.interp(np.log(self.temp_values), np.log(Tc), np.asarray(y, dtype=float)[order])

    def _cluster_quantities(self, cid):
        info = self.clusters[cid]
        pt = info.get("thermo_pt")
        out = {}
        if info.get("eigenvalues") is not None:
            out.update(self.calculate_thermodynamic_quantities(info["eigenvalues"]))
        elif pt is not None:
            e = self._interp_pt(cid, pt["energy"]) * self.e_scale
            c = self._interp_pt(cid, pt["specific_heat"])
            s = self._interp_pt(cid, pt["entropy"])
            f = (self._interp_pt(cid, pt["free_energy"]) * self.e_scale if "free_energy" in pt
                 else e - self.temp_values * s)
            out = {"energy": e, "specific_heat": c, "entropy": s, "free_energy": f}
            if self.SI:
                for k in _SI_SCALED:
                    out[k] = out[k] * R_GAS
        else:
            raise ValueError(f"cluster {cid}: neither eigenvalues nor P(T) available")
        for name in self.observables:
            key = "obs:" + name
            if pt is None or key not in pt:
                raise RuntimeError(
                    f"cluster {cid} has no data for observable {name!r}: rerun the ED step with "
                    f"--observables including {name} (the eigenvalue tier does not evaluate observables).")
            out[name] = self._interp_pt(cid, pt[key])
        return out

    def _cluster_errors(self, cid):
        pt = self.clusters[cid].get("thermo_pt")
        if pt is None:
            return None
        out = {}
        for prop in self.properties:
            key = f"std_error_obs:{prop}" if prop in self.observables else f"std_error_{prop}"
            if key not in pt:
                continue
            err = self._interp_pt(cid, pt[key])
            if prop in _ENERGY_LIKE:
                err = err * self.e_scale
            if self.SI and prop in _SI_SCALED:
                err = err * R_GAS
            out[prop] = err
        return out or None

    # ------------------------------------------------------------------ weights

    def calculate_weights(self):
        if not hasattr(self, "subcluster_info"):
            self.read_subcluster_info()
        order_list = self._topological_sort_clusters()
        self.weights = {p: {} for p in self.properties}
        self.weight_errs2 = {p: {} for p in self.properties}
        self.valid_weights = set()
        # Disorder averages: track every weight as a linear combination of cluster averages,
        # W(c) = sum_d coef[c][d] P(d), for exact error propagation (module docstring).
        self.linear_errors = any(i.get("disorder_avg") for i in self.clusters.values())
        self.coef = {}
        self.cluster_var = {p: {} for p in self.properties}
        for cid, order in order_list:
            info = self.clusters[cid]
            if info.get("eigenvalues") is None and "thermo_pt" not in info:
                print(f"  Cluster {cid} (order {order}): SKIPPED (no data)")
                continue
            subs = self.get_subclusters(cid)
            missing = [s for s in subs if s not in self.valid_weights]
            if missing:
                print(f"  Cluster {cid} (order {order}): SKIPPED - missing subcluster weights {missing}")
                continue
            q = self._cluster_quantities(cid)
            errs = self._cluster_errors(cid)
            if self.linear_errors:
                coef = {cid: 1.0}
                for s, y in subs.items():
                    for d, a in self.coef[s].items():
                        coef[d] = coef.get(d, 0.0) - y * a
                self.coef[cid] = coef
            for prop in self.properties:
                w = np.array(q[prop], dtype=float)
                e2 = np.square(errs[prop]) if errs and prop in errs else None
                for s, y in subs.items():
                    w = w - y * self.weights[prop][s]
                    se = self.weight_errs2[prop].get(s)
                    if se is not None and not self.linear_errors:
                        e2 = (0 if e2 is None else e2) + y * y * se
                if self.linear_errors:
                    var = self.cluster_var[prop]
                    if e2 is not None:
                        var[cid] = e2
                    e2 = None
                    for d, a in coef.items():
                        if d in var:
                            e2 = (0 if e2 is None else e2) + a * a * var[d]
                self.weights[prop][cid] = w
                if e2 is not None and np.any(e2 > 0):
                    self.weight_errs2[prop][cid] = e2
            cv_e2 = self.weight_errs2["specific_heat"].get(cid)
            if cv_e2 is not None:
                ws = float(np.max(np.abs(self.weights["specific_heat"][cid])))
                es = float(np.max(np.sqrt(cv_e2)))
                if ws > 0 and es > 0.5 * ws:
                    print(f"  WARNING: cluster {cid} (order {order}): propagated stochastic error on "
                          f"W_Cv (max sigma = {es:.3g}) is {es / ws:.1%} of max|W_Cv| = {ws:.3g} -- "
                          "this cluster's NLCE contribution is noise-dominated.")
            elif info.get("is_stochastic"):
                print(f"  WARNING: cluster {cid} (order {order}) is stochastic (OFTLM) without "
                      "std_error data; its weight's noise is unquantified.")
            self.valid_weights.add(cid)

    # ------------------------------------------------------------------ summation

    def order_contributions(self, prop, order_cutoff=None):
        by_order = defaultdict(lambda: np.zeros_like(self.temp_values))
        for cid, w in self.weights[prop].items():
            o = self.clusters[cid]["order"]
            if order_cutoff is not None and o > order_cutoff:
                continue
            by_order[o] = by_order[o] + w * self.clusters[cid]["multiplicity"]
        return dict(by_order)

    def _sum_coefficients(self, orders, order_cutoff=None):
        """(cluster ids, A) with A[k, j] the coefficient of cluster j's average in the partial
        sum through ``orders[k]`` (linear error propagation; disorder averages only)."""
        ids = sorted(self.coef)
        col = {d: j for j, d in enumerate(ids)}
        A = np.zeros((len(orders), len(ids)))
        for cid, coef in self.coef.items():
            o = self.clusters[cid]["order"]
            if order_cutoff is not None and o > order_cutoff:
                continue
            rows = [k for k, ok in enumerate(orders) if ok >= o]
            L = self.clusters[cid]["multiplicity"]
            for d, a in coef.items():
                A[rows, col[d]] += L * a
        return ids, A

    def partial_sums(self, prop, order_cutoff=None):
        """(orders, S) with S[k] the per-site sum through orders[k]."""
        return partial_sums_from_orders(self.order_contributions(prop, order_cutoff))

    # Back-compatible method names (analysis scripts call these on the kernel object).
    def euler_resummation(self, partial_sums, l=3):
        return euler_sum(partial_sums, l)

    def wynn_epsilon(self, sequence, cycles=None):
        return wynn_epsilon(sequence, cycles)

    def apply_resummation(self, partial_sums, method="euler"):
        return resum(partial_sums, _RESUM_ALIAS.get(method, method),
                     euler_terms=self.euler_terms, wynn_cycles=self.wynn_cycles)

    euler_terms = 3
    wynn_cycles = 2
    resum_min_order = 1
    trust_tol = 0.01
    linear_errors = False       # set by calculate_weights (disorder averages present)

    def sum_nlc(self, resummation_method="euler", order_cutoff=None, fix_negative_cv=False):
        method = _RESUM_ALIAS.get(resummation_method, resummation_method)
        if method in ("shanks", "aitken"):
            method, cycles = "wynn", 1
        else:
            cycles = self.wynn_cycles
        results = {"orders": None}
        for prop in self.properties:
            contrib = self.order_contributions(prop, order_cutoff)
            if not contrib:
                print(f"Warning: no weights for {prop}")
                results[prop] = np.zeros_like(self.temp_values)
                continue
            orders, S = partial_sums_from_orders(contrib)
            results["orders"] = orders
            results[f"{prop}_partial"] = S
            sel = [i for i, o in enumerate(orders) if o >= self.resum_min_order] or [len(orders) - 1]
            seq = S[sel]
            results[f"{prop}_euler"] = euler_sum(seq, self.euler_terms)
            results[f"{prop}_wynn"] = wynn_epsilon(seq, cycles)
            results[f"{prop}_bare_last"] = S[-1].copy()
            results[f"{prop}_bare_prev"] = S[-2].copy() if len(S) >= 2 else S[-1].copy()
            if method == "auto":
                # Euler needs a few orders to act on; with fewer than four in the sequence the
                # bare highest order is reported (as the pre-2026-11 'auto' effectively did).
                method_p = "euler" if len(seq) >= 4 else "direct"
            else:
                method_p = method
            results.setdefault("method", {})[prop] = method_p
            if method_p == "direct":
                results[prop] = S[-1].copy()
            elif method_p == "euler":
                results[prop] = results[f"{prop}_euler"].copy()
            elif method_p == "wynn":
                results[prop] = results[f"{prop}_wynn"].copy()
            else:
                raise ValueError(f"unknown resummation method {resummation_method!r}")
            if self.linear_errors:
                var = self.cluster_var.get(prop) or {}
                if var:
                    ids, A = self._sum_coefficients(orders, order_cutoff)
                    V = np.array([var.get(d, np.zeros_like(self.temp_values)) for d in ids])
                    var_S = (A * A) @ V                     # [order, T]
                    results[f"{prop}_partial_stderr"] = np.sqrt(var_S)
                    if method_p == "euler":
                        e = euler_sum(A[sel], self.euler_terms)
                        tot2 = (e * e) @ V
                    else:                                   # direct (exact) or wynn (bare last)
                        tot2 = var_S[-1]
                    if np.any(tot2 > 0):
                        results[f"{prop}_stderr"] = np.sqrt(tot2)
                continue
            errs2 = self.weight_errs2.get(prop) or {}
            tot2 = np.zeros_like(self.temp_values)
            for cid, e2 in errs2.items():
                if order_cutoff is not None and self.clusters[cid]["order"] > order_cutoff:
                    continue
                tot2 = tot2 + self.clusters[cid]["multiplicity"] ** 2 * e2
            if np.any(tot2 > 0):
                results[f"{prop}_stderr"] = np.sqrt(tot2)

        # Trusted-T criterion: last two bare orders AND Euler vs Wynn agree to trust_tol.
        trusted = {}
        for prop in self.properties:
            if f"{prop}_euler" not in results:
                continue
            last = results[f"{prop}_bare_last"]
            scale = np.maximum(np.abs(last), 1e-2 * float(np.max(np.abs(last))) + 1e-300)
            ok = ((np.abs(last - results[f"{prop}_bare_prev"]) / scale < self.trust_tol)
                  & (np.abs(results[f"{prop}_euler"] - results[f"{prop}_wynn"]) / scale < self.trust_tol))
            idx = np.argsort(self.temp_values)
            oks = ok[idx]
            j = len(oks) - 1
            while j >= 0 and oks[j]:
                j -= 1
            trusted[prop] = float(self.temp_values[idx][j + 1]) if j < len(oks) - 1 else None
        results["trusted_T"] = trusted

        if "specific_heat" in results:
            neg = self.temp_values[results["specific_heat"] < 0]
            if neg.size:
                print(f"WARNING: negative specific heat at {neg.size} temperatures "
                      f"[{neg.min():.4e}, {neg.max():.4e}]: the expansion is not converged there.")
                if fix_negative_cv:
                    print("         --fix_negative_cv is no longer applied (it replaced data by a "
                          "derivative of a non-converged energy); use the trusted-T window instead.")
        return results

    def run(self, resummation_method="euler", order_cutoff=None, fix_negative_cv=False):
        print("Reading cluster information...")
        self.read_clusters()
        print("Reading ED results...")
        self.read_eigenvalues()
        print("Calculating weights...")
        self.read_subcluster_info()
        self.calculate_weights()
        print("Performing NLC summation...")
        return self.sum_nlc(resummation_method, order_cutoff, fix_negative_cv)


# ---------------------------------------------------------------------------- CLI


_LABELS = {"energy": "Energy", "specific_heat": "Specific_Heat", "entropy": "Entropy",
           "free_energy": "Free_Energy"}


def write_outputs(nlc: NLCExpansion, results: dict, output_dir: str, plot: bool = False) -> None:
    os.makedirs(output_dir, exist_ok=True)
    T = nlc.temp_values
    for prop in nlc.properties:
        if prop not in results:
            continue
        label = _LABELS.get(prop, prop)
        err = results.get(f"{prop}_stderr")
        with open(os.path.join(output_dir, f"nlc_{prop}.txt"), "w") as f:
            if err is not None:
                f.write(f"# Temperature\t{label}\tStd_Error\n")
                for i, t in enumerate(T):
                    f.write(f"{t:.16e}\t{results[prop][i]:.16e}\t{err[i]:.8e}\n")
            else:
                f.write(f"# Temperature\t{label}\n")
                for i, t in enumerate(T):
                    f.write(f"{t:.16e}\t{results[prop][i]:.16e}\n")
        S = results.get(f"{prop}_partial")
        if S is not None:
            with open(os.path.join(output_dir, f"nlc_partial_sums_{prop}.txt"), "w") as f:
                f.write("# Temperature" + "".join(f"\torder_{o}" for o in results["orders"]) + "\n")
                for i, t in enumerate(T):
                    f.write(f"{t:.16e}" + "".join(f"\t{S[k, i]:.16e}" for k in range(S.shape[0])) + "\n")
        E = results.get(f"{prop}_partial_stderr")
        if E is not None:
            with open(os.path.join(output_dir, f"nlc_partial_sums_{prop}_stderr.txt"), "w") as f:
                f.write("# Standard error of each partial sum (disorder sampling)\n")
                f.write("# Temperature" + "".join(f"\torder_{o}" for o in results["orders"]) + "\n")
                for i, t in enumerate(T):
                    f.write(f"{t:.16e}" + "".join(f"\t{E[k, i]:.8e}" for k in range(E.shape[0])) + "\n")
    props = [p for p in nlc.properties if f"{p}_euler" in results]
    with open(os.path.join(output_dir, "nlc_resummation_comparison.txt"), "w") as f:
        f.write("# Per-temperature comparison of resummation schemes (Euler on the last "
                f"{nlc.euler_terms} orders, Wynn up to {nlc.wynn_cycles} cycles, sequence from order "
                f"{nlc.resum_min_order}).\n")
        f.write("# T" + "".join(f"\t{p}_{s}" for p in props
                                for s in ("euler", "wynn", "bare_last", "bare_prev")) + "\n")
        for i, t in enumerate(T):
            f.write(f"{t:.16e}" + "".join(f"\t{results[f'{p}_{s}'][i]:.16e}" for p in props
                                         for s in ("euler", "wynn", "bare_last", "bare_prev")) + "\n")
    with open(os.path.join(output_dir, "nlc_convergence_summary.txt"), "w") as f:
        f.write(f"# Trusted for T >= trusted_T_min: last two bare orders AND Euler vs Wynn agree "
                f"to {nlc.trust_tol:.0%}\n")
        for prop, t_star in results.get("trusted_T", {}).items():
            f.write(f"{prop}\ttrusted_T_min\t{t_star:.8e}\n" if t_star is not None
                    else f"{prop}\ttrusted_T_min\tNONE\n")
            err = results.get(f"{prop}_stderr")
            if err is not None:
                f.write(f"{prop}\tmax_stochastic_stderr\t{float(np.max(err)):.8e}\n")
    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            for prop in props:
                fig, ax = plt.subplots(figsize=(7, 5))
                S = results[f"{prop}_partial"]
                for k, o in enumerate(results["orders"]):
                    ax.plot(T, S[k], lw=0.8, alpha=0.6, label=f"order {o}")
                ax.plot(T, results[f"{prop}_euler"], "k-", lw=1.6, label="Euler")
                ax.plot(T, results[f"{prop}_wynn"], "k--", lw=1.2, label="Wynn")
                t_star = results["trusted_T"].get(prop)
                if t_star:
                    ax.axvline(t_star, color="gray", ls=":")
                ax.set_xscale("log"); ax.set_xlabel("T"); ax.set_ylabel(f"{prop} per site")
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(os.path.join(output_dir, f"nlc_{prop}.png"), dpi=120)
                plt.close(fig)
        except Exception as exc:  # plotting must never fail a run
            print(f"Plotting skipped: {exc}")


def summarize(cluster_dir, eigenvalue_dir, *, temp_min=1e-4, temp_max=1.0, temp_bins=200,
              resummation_method="auto", euler_terms=3, wynn_cycles=2, resum_min_order=1, trust_tol=0.01,
              order_cutoff=None, SI_units=False, energy_unit="dimensionless", observables=(),
              measure_spin=False, fix_negative_cv=False):
    """The pyrochlore NLCE sum of one run's clusters: (NLCExpansion, results dict). Used in-process by the
    ``qed-nlce`` workflow and by :func:`main`."""
    nlc = NLCExpansion(cluster_dir, eigenvalue_dir, temp_min, temp_max, temp_bins, measure_spin, SI_units,
                       energy_unit=energy_unit, observables=list(observables))
    nlc.euler_terms = euler_terms
    nlc.wynn_cycles = wynn_cycles
    nlc.resum_min_order = resum_min_order
    nlc.trust_tol = trust_tol
    results = nlc.run(resummation_method=resummation_method, order_cutoff=order_cutoff,
                      fix_negative_cv=fix_negative_cv)
    for prop, t_star in results["trusted_T"].items():
        print(f"  {prop}: trusted for T >= {t_star:.4g}" if t_star is not None
              else f"  {prop}: NO trusted window at {nlc.trust_tol:.0%}")
    return nlc, results


def result_tree(nlc: NLCExpansion, results: dict) -> dict:
    """The arrays of one point for ``nlce.h5`` (layout: :mod:`qed_nlce.results`)."""
    tree = {"T": np.asarray(nlc.temp_values, dtype=float),
            "_attrs": {"kernel": "pyrochlore", "euler_terms": int(nlc.euler_terms),
                       "wynn_cycles": int(nlc.wynn_cycles), "resum_min_order": int(nlc.resum_min_order),
                       "trust_tol": float(nlc.trust_tol)}}
    if results.get("orders") is not None:
        tree["orders"] = np.asarray(results["orders"], dtype=int)
    for prop in nlc.properties:
        if prop not in results:
            continue
        g = {"value": results[prop]}
        for src, dst in (("partial", "partial"), ("euler", "euler"), ("wynn", "wynn"), ("stderr", "stderr"),
                         ("partial_stderr", "partial_stderr")):
            if f"{prop}_{src}" in results:
                g[dst] = results[f"{prop}_{src}"]
        t_star = results.get("trusted_T", {}).get(prop)
        g["_attrs"] = {"method": results.get("method", {}).get(prop, "none"),
                       "trusted_T_min": float(t_star) if t_star is not None else float("nan")}
        tree[prop] = g
    return tree


def main(argv=None):
    parser = argparse.ArgumentParser(description="NLCE summation (pyrochlore kernel)")
    parser.add_argument("--cluster_dir", required=True)
    parser.add_argument("--eigenvalue_dir", required=True)
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--resummation_method", default="auto",
                        choices=["auto", "direct", "none", "euler", "wynn", "shanks", "aitken", "pade",
                                 "theta", "robust", "wynn_multi", "brezinski", "entropy_derived"],
                        help="Curve written to nlc_<prop>.txt (auto: Euler with >= 4 orders in the sequence, else the bare sum). Euler, Wynn and the "
                             "bare partial sums are always written as well.")
    parser.add_argument("--euler_resum", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--euler_terms", type=int, default=3,
                        help="Euler transform acts on the last N orders (default 3)")
    parser.add_argument("--wynn_cycles", type=int, default=2,
                        help="Wynn epsilon cycles, at most (default 2: last 5 partial sums)")
    parser.add_argument("--resum_min_order", type=int, default=1,
                        help="Lowest order whose partial sum enters the resummed sequence (default 1; "
                             "order 0 = single sites)")
    parser.add_argument("--trust_tol", type=float, default=0.01)
    parser.add_argument("--order_cutoff", type=int)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--SI_units", action="store_true")
    parser.add_argument("--energy_unit", type=str, default="dimensionless",
                        choices=["dimensionless", "K", "meV"])
    parser.add_argument("--temp_min", type=float, default=1e-4)
    parser.add_argument("--temp_max", type=float, default=1.0)
    parser.add_argument("--temp_bins", type=int, default=200)
    parser.add_argument("--observables", type=str, default="",
                        help="Comma-separated observables to sum (need per-cluster data from ED)")
    parser.add_argument("--measure_spin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--compare_methods", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--save_comparison", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fix_negative_cv", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    method = "euler" if (args.euler_resum and args.resummation_method == "auto") else args.resummation_method
    nlc, results = summarize(
        args.cluster_dir, args.eigenvalue_dir, temp_min=args.temp_min, temp_max=args.temp_max,
        temp_bins=args.temp_bins, resummation_method=method, euler_terms=args.euler_terms,
        wynn_cycles=args.wynn_cycles, resum_min_order=args.resum_min_order, trust_tol=args.trust_tol,
        order_cutoff=args.order_cutoff, SI_units=args.SI_units, energy_unit=args.energy_unit,
        observables=[x.strip() for x in args.observables.split(",") if x.strip()],
        measure_spin=args.measure_spin, fix_negative_cv=args.fix_negative_cv)
    write_outputs(nlc, results, args.output_dir, plot=args.plot)
    print(f"NLC calculation completed! Results saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
