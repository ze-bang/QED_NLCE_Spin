#!/usr/bin/env python3
"""How far double-precision rounding alone moves NLCE partial sums, order by order (``qed-nlce --model``).

Two paths that build and diagonalize the same cluster Hamiltonians in a different way (different term order,
symmetry blocks, LAPACK calls) give eigenvalues that differ at the rounding level, about eps * ||H||. The NLCE
weights W(c) = P(c) - sum_s Y_cs W(s) cancel the cluster property P(c) against its subclusters, so these differences
grow with the order. This script measures that growth for one model, so that a difference between two paths can be
judged against it.

Runs, all with the ``--model`` path (qed_nlce.spinmodel.run, one process):
  ref    : the plain run.
  noise  : every cluster eigenvalue moved by eps * max|E| * u, u uniform in [-1, 1] (seeded); same formulas.
  raw    : the same eigenvalues, E, C, S from the formulas of the triangular kernel (run/NLC_sum_triangular.py:
           <E> and <E^2> from raw eigenvalues, C = (<E^2> - <E>^2) / T^2, S = ln Z + (<E> - E0) / T).
Reported per order, against ref, as in scripts/validate_spin_model_nlce.py: max |d E| / max(1, |E|), max |d(C T^2)|,
max |d(T S)|. With --validation, the same numbers of a validation.json "same_numbers" case are printed beside.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import qed_nlce.run.NLC_sum as nlc_sum  # noqa: E402
from qed_nlce.spinmodel import run  # noqa: E402
from qed_nlce.spinmodel.examples import pyrochlore_document, triangular_document  # noqa: E402
from qed_nlce.spinmodel.run import t3_commit  # noqa: E402

CASES = {
    # same models and expansions as scripts/validate_spin_model_nlce.py
    "tri_xxz_field": (lambda: triangular_document(J1=1.0, Jz_ratio=0.7, h=0.3), "up"),
    "pyro_xxz_zero_field": (lambda: pyrochlore_document(Jxx=-0.3, Jyy=-0.3, Jzz=1.0), "up,down"),
}
EPS = np.finfo(float).eps


def measure(S, R, T) -> list:
    rows = []
    for k in range(len(R["energy"])):
        e = np.abs(S["energy"][k] - R["energy"][k]) / np.maximum(1.0, np.abs(R["energy"][k]))
        c = np.abs(S["specific_heat"][k] - R["specific_heat"][k]) * T ** 2
        s = np.abs(S["entropy"][k] - R["entropy"][k]) * T
        rows.append({"energy_rel": float(e.max()), "CT2_abs": float(c.max()), "TS_abs": float(s.max())})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", default="tri_xxz_field", choices=sorted(CASES))
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--validation", default=None, help="validation.json of scripts/validate_spin_model_nlce.py")
    ap.add_argument("--out", required=True, help="JSON report")
    a = ap.parse_args(argv)

    T = np.logspace(np.log10(0.05), np.log10(50.0), 40)      # the grid of the validation script
    make_doc, exp = CASES[a.case]
    plain = nlc_sum.spectrum_thermodynamics
    rng = np.random.default_rng(a.seed)
    old = SimpleNamespace(temp_values=T, e_scale=1.0, SI=False)
    from qed_nlce.run.NLC_sum_triangular import NLCExpansionTriangular as NLCExpansion
    mode = {"m": "ref"}

    def patched(evals, Tg, **kw):
        ev = np.asarray(evals, dtype=float)
        if mode["m"] == "noise":
            ev = ev + EPS * np.max(np.abs(ev)) * rng.uniform(-1.0, 1.0, ev.size)
        out = plain(ev, Tg, **kw)
        if mode["m"] == "raw":
            out.update(NLCExpansion.calculate_thermodynamic_quantities(old, ev))
        return out

    nlc_sum.spectrum_thermodynamics = patched        # read by spinmodel.run._cluster_thermo at call time
    res = {}
    for m in ("ref", "noise", "raw"):
        mode["m"] = m
        r = run(make_doc(), exp, a.order, T, workers=1, log=lambda s: None)
        res[m] = {p: np.asarray(r["partial_sums"][p]) for p in ("energy", "specific_heat", "entropy")}
        orders = r["orders"]
    rep = {"t3_commit": t3_commit(), "case": a.case, "expansion": exp, "order": a.order, "seed": a.seed,
           "orders": orders, "noise": measure(res["noise"], res["ref"], T), "raw": measure(res["raw"], res["ref"], T)}
    seen = None
    if a.validation:
        v = json.loads(Path(a.validation).read_text())["same_numbers"][a.case]["per_order"]
        seen = [{"energy_rel": e["max_rel_diff"], "CT2_abs": c["max_abs_diff_CT2"], "TS_abs": s["max_abs_diff_TS"]}
                for e, c, s in zip(v["energy"], v["specific_heat"], v["entropy"])]
        rep["validation"] = a.validation
        rep["observed"] = seen
    Path(a.out).write_text(json.dumps(rep, indent=1))

    print(f"{a.case}, {exp} expansion, QED_NLCE_Spin {rep['t3_commit']}: change of the partial sums, per order")
    print("order | eigenvalue noise eps*max|E|      | triangular-kernel formulas       | observed (validation)")
    print("      |  dE/max(1,E)  d(CT^2)   d(TS)   |  dE/max(1,E)  d(CT^2)   d(TS)   |  dE/max(1,E)  d(CT^2)   d(TS)")
    for k, o in enumerate(orders):
        cols = [rep["noise"][k], rep["raw"][k]] + ([seen[k]] if seen and k < len(seen) else [])
        print(f"{o:5d} | " + " | ".join(f"{c['energy_rel']:10.1e} {c['CT2_abs']:8.1e} {c['TS_abs']:8.1e}"
                                       for c in cols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
