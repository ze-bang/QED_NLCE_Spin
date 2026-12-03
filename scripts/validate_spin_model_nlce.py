#!/usr/bin/env python3
"""Validation of ``qed-nlce --model`` (qed_nlce.spinmodel) beyond the test suite. Writes one JSON report.

1. Published table: the square-lattice site expansion (Heisenberg model, nearest neighbours) gives the linked
   clusters per site and the topologically distinct clusters of Tang, Khatami, Rigol, Comput. Phys. Commun. 184,
   557 (2013), Table 2, orders 1 .. --square_order (knowledge/square_lattice_site_nlce.md).
2. Same numbers: the built-in geometries (``--geometry pyrochlore``, ``--geometry triangular_triangle``) and
   ``--model`` with the same model written as a spin_model file (qed_nlce.spinmodel.examples) give the same partial
   sums at every order. Reported per property and order: the largest |difference|, relative to max(1, |value|),
   and for C also the variance C T^2 (the triangular kernel computes <E^2> - <E>^2 from raw eigenvalues).
3. Square-lattice Heisenberg thermodynamics by the site expansion to --square_ed_order, with the exact
   high-temperature coefficient C T^2 -> 3/8 per site (Var(S_i . S_j) = 3/16 per bond, two bonds per site).

Built-in runs go to $SLURM_TMPDIR (node-local disk) when set, to keep /scratch file counts low.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qed_nlce.spinmodel import LatticeModel, enumerate_clusters, run  # noqa: E402
from qed_nlce.spinmodel.examples import (pyrochlore_document, square_heisenberg_document,  # noqa: E402
                                         triangular_document)
from qed_nlce.spinmodel.run import t3_commit  # noqa: E402

TABLE2 = {1: (1, 1), 2: (2, 1), 3: (6, 1), 4: (19, 3), 5: (63, 4), 6: (216, 10), 7: (760, 19), 8: (2725, 51),
          9: (9910, 112), 10: (36446, 300), 11: (135268, 746), 12: (505861, 2042)}


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def published_table(order: int) -> dict:
    t0 = time.monotonic()
    cs = enumerate_clusters(LatticeModel.from_document(square_heisenberg_document(), "site"), order, log=log)
    rows, ok = [], True
    for n in range(1, order + 1):
        emb = cs.embeddings_per_order[n]
        topo = sum(1 for c in cs.clusters if c.order == n)
        sum_l = sum(c.L for c in cs.clusters if c.order == n)
        good = (emb, topo) == TABLE2[n] and abs(sum_l - emb) < 1e-9
        ok &= good
        rows.append({"order": n, "embeddings_per_site": emb, "sum_L": sum_l, "topological": topo,
                     "published": list(TABLE2[n]), "match": good})
    return {"pass": ok, "rows": rows, "seconds": round(time.monotonic() - t0, 1)}


def builtin(work: Path, tag: str, argv: list, order: int, T, triangular: bool) -> dict:
    from qed_nlce.cli import main as nlce_main
    base = work / tag
    rc = nlce_main([*argv, "--pipeline=full_ed", f"--max_order={order}", f"--base_dir={base}", "--no_cache",
                    f"--temp_min={T[0]}", f"--temp_max={T[-1]}", f"--temp_bins={len(T)}", "--parallel",
                    f"--num_cores={os.cpu_count()}"])
    if rc != 0:
        raise RuntimeError(f"built-in run {tag} failed ({rc})")
    d = base / f"nlc_results_order_{order}"
    out = {}
    props = ("energy", "specific_heat", "entropy") + (() if triangular else ("free_energy",))
    for p in props:
        a = np.loadtxt(d / (f"nlc_{p}_by_order.txt" if triangular else f"nlc_partial_sums_{p}.txt"))
        out[p] = a[:, 1:].T
        Tb = a[:, 0]
    if not np.allclose(Tb, T, rtol=1e-12):
        raise RuntimeError(f"{tag}: temperature grids differ")
    return out


def compare(old: dict, res: dict, T) -> dict:
    out = {}
    for p, S_old in old.items():
        S_new = np.asarray(res["partial_sums"][p])
        if S_new.shape != S_old.shape:
            raise RuntimeError(f"{p}: partial sums of shape {S_new.shape} (--model) and {S_old.shape} (built-in)")
        rows = []
        for k, o in enumerate(res["orders"]):
            d = np.abs(S_new[k] - S_old[k]) / np.maximum(1.0, np.abs(S_old[k]))
            i = int(np.argmax(d))
            row = {"order": o, "max_rel_diff": float(d[i]), "at_T": float(T[i])}
            if p in ("specific_heat", "entropy"):        # energy-scale forms C T^2 and T S
                q = "CT2" if p == "specific_heat" else "TS"
                dv = np.abs(S_new[k] - S_old[k]) * T ** (2 if p == "specific_heat" else 1)
                j = int(np.argmax(dv))
                row.update({f"max_abs_diff_{q}": float(dv[j]), f"{q}_at_T": float(T[j])})
            rows.append(row)
        out[p] = rows
    return out


def same_numbers(work: Path, cases, T, workers: int) -> dict:
    report = {}
    for tag, argv, doc, exp, order, tri in cases:
        t0 = time.monotonic()
        log(f"{tag}: built-in path, order {order}")
        old = builtin(work, tag, argv, order, T, tri)
        t1 = time.monotonic()
        log(f"{tag}: --model path ({exp} expansion)")
        res = run(doc, exp, order, T, workers=workers, log=log)
        cmp = compare(old, res, T)
        worst = {p: max(r["max_rel_diff"] for r in rows) for p, rows in cmp.items() if isinstance(rows, list)}
        worst_var = max(r["max_abs_diff_CT2"] for r in cmp["specific_heat"])
        worst_ts = max(r["max_abs_diff_TS"] for r in cmp["entropy"])
        n_old = len(list((work / tag).glob(f"clusters_order_{order}/cluster_info_order_{order}/cluster_*_order_*.dat")))
        report[tag] = {"order": order, "expansion": exp, "builtin_argv": argv, "worst_rel_diff": worst,
                       "worst_abs_diff_CT2": worst_var, "worst_abs_diff_TS": worst_ts,
                       "per_order": cmp,
                       "clusters_builtin": n_old, "clusters_model": len(res["clusters"]),
                       "seconds_builtin": round(t1 - t0, 1), "seconds_model": round(time.monotonic() - t1, 1),
                       "model_hash_default_cluster": res["model"].get("model_hash_default_cluster")}
        log(f"{tag}: worst relative difference {worst}, worst |d(C T^2)| {worst_var:.3g}, |d(T S)| {worst_ts:.3g}; "
            f"clusters built-in {n_old}, --model {len(res['clusters'])}")
    return report


def square_thermo(order: int, workers: int) -> dict:
    T = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e5, 1e6])
    res = run(square_heisenberg_document(), "site", order, T, workers=workers, log=log)
    ct2 = float(np.asarray(res["partial_sums"]["specific_heat"])[-1, -1] * T[-1] ** 2)
    keep = {p: {str(o): [float(x) for x in np.asarray(res["partial_sums"][p])[k, :6]]
                for k, o in enumerate(res["orders"])} for p in ("energy", "entropy", "specific_heat")}
    return {"T": T[:6].tolist(), "partial_sums": keep,
            "euler": {p: res["euler"][p][:6] for p in ("energy", "entropy", "specific_heat")},
            "wynn": {p: res["wynn"][p][:6] for p in ("energy", "entropy", "specific_heat")},
            "CT2_at_1e6": ct2, "CT2_exact": 0.375, "CT2_rel_err": abs(ct2 / 0.375 - 1),
            "clusters": len(res["clusters"]), "seconds": res["seconds"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--square_order", type=int, default=12)
    ap.add_argument("--square_ed_order", type=int, default=12)
    ap.add_argument("--pyro_order", type=int, default=4)
    ap.add_argument("--tri_order", type=int, default=6)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"t3_commit": t3_commit(), "host": os.uname().nodename, "cpus": os.cpu_count()}
    try:
        import qed
        import spin_model
        rep["qed"] = f"{qed.__version__} {qed.__file__}"
        rep["spin_model"] = f"{spin_model.__version__} {spin_model.commit()}"
    except ImportError as exc:
        rep["import_error"] = str(exc)

    def save():
        (out / "validation.json").write_text(json.dumps(rep, indent=1))

    log("1. published table")
    rep["published_table"] = published_table(a.square_order)
    save()
    log(f"   pass = {rep['published_table']['pass']}")

    T = np.logspace(np.log10(0.05), np.log10(50.0), 40)
    J0 = dict(Jxx=-0.3, Jyy=-0.3, Jzz=1.0)
    J1 = dict(Jxx=-0.4, Jyy=-1.0, Jzz=1.3)
    cases = [
        ("pyro_xxz_zero_field", ["--geometry=pyrochlore", "--Jxx=-0.3", "--Jyy=-0.3", "--Jzz=1.0"],
         pyrochlore_document(**J0), "up,down", a.pyro_order, False),
        ("pyro_nonkramers_111_field", ["--geometry=pyrochlore", "--Jxx=-0.4", "--Jyy=-1.0", "--Jzz=1.3", "--h=0.8"],
         pyrochlore_document(h=0.8, **J1), "up,down", a.pyro_order, False),
        ("tri_xxz_field", ["--geometry=triangular_triangle", "--model=xxz_j1j2", "--J1=1.0", "--Jz_ratio=0.7",
                           "--h=0.3"], triangular_document(J1=1.0, Jz_ratio=0.7, h=0.3), "up", a.tri_order, True),
    ]
    work = Path(os.environ.get("SLURM_TMPDIR") or tempfile.mkdtemp(prefix="t3_any_lattice_"))
    log(f"2. same numbers (built-in runs in {work})")
    rep["same_numbers"] = same_numbers(work, cases, T, a.workers)
    save()

    log("3. square Heisenberg site expansion thermodynamics")
    rep["square_heisenberg"] = square_thermo(a.square_ed_order, a.workers)
    save()
    log(f"   C T^2 at T = 1e6: {rep['square_heisenberg']['CT2_at_1e6']:.8f} (exact 0.375)")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
