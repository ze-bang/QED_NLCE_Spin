"""Pack old ``qed-nlce`` output trees into one ``nlce.h5``.

Before the one-file output, a run wrote a folder tree: ``nlc_results_order_<N>/`` with text tables (and
``clusters_order_<N>/``, ``hamiltonians_order_<N>/``, ``ed_results_order_<N>/`` intermediates), or, for
``--model`` runs, ``nlce_spin_model.json``. This reads the summed results of every such run below a folder and
writes them as points of one ``nlce.h5`` (layout: :mod:`qed_nlce.results`), so the trees can be archived::

    python -m qed_nlce.convert OLD_FOLDER --out old_runs.h5

Each run folder becomes one point whose ``params`` are ``{"source": <run folder relative to OLD_FOLDER>,
"order": N}``; old trees do not record their arguments, so ``args`` is empty. The cluster list of a run
(``clusters_order_N/cluster_info_order_N``), when present, is stored once per distinct content. Points already in
the output (same source and order) are skipped, so a conversion can be rerun. Nothing is deleted: removing the old
trees afterwards is the owner's call. Intermediate files (Hamiltonians, per-cluster ED results) are not converted.

Read the result with ``qed_nlce.load(path)``; find a run with ``run.find(source="grid/J1_h0")``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

from .results import ResultsFile, cluster_dir_files, point_key

__all__ = ["read_tree", "find_runs", "convert", "main"]

_ORDER_DIR = re.compile(r"^nlc_results_order_(\d+)$")
_TRI_PROPS = ("energy", "specific_heat", "entropy")


def _header(path: str) -> list:
    """Column names of a text table: the last '#' line before the data, split on whitespace."""
    last = []
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            last = line[1:].split()
    return last


def _table(path: str) -> np.ndarray:
    return np.atleast_2d(np.loadtxt(path, comments="#"))


def read_tree(nlc_dir: str) -> dict:
    """The arrays of one old ``nlc_results_order_<N>`` folder, in the ``nlce.h5`` point layout."""
    files = set(os.listdir(nlc_dir))
    tree: dict = {}
    if any(f.startswith("nlc_partial_sums_") for f in files):                     # pyrochlore kernel
        tree["_attrs"] = {"kernel": "pyrochlore", "converted_from": "text"}
        props = sorted(f[len("nlc_partial_sums_"):-4] for f in files
                       if f.startswith("nlc_partial_sums_") and f.endswith(".txt") and not f.endswith("_stderr.txt"))
        comp = None
        if "nlc_resummation_comparison.txt" in files:
            p = os.path.join(nlc_dir, "nlc_resummation_comparison.txt")
            comp = dict(zip(_header(p), _table(p).T))
        trusted = {}
        if "nlc_convergence_summary.txt" in files:
            with open(os.path.join(nlc_dir, "nlc_convergence_summary.txt")) as f:
                for line in f:
                    c = line.split()
                    if len(c) == 3 and c[1] == "trusted_T_min":
                        trusted[c[0]] = float("nan") if c[2] == "NONE" else float(c[2])
        for prop in props:
            p = os.path.join(nlc_dir, f"nlc_partial_sums_{prop}.txt")
            a = _table(p)
            tree["T"] = a[:, 0]
            tree["orders"] = np.array([int(h.split("_", 1)[1]) for h in _header(p)[1:]], dtype=int)
            g = {"partial": a[:, 1:].T.copy()}
            if f"nlc_{prop}.txt" in files:
                v = _table(os.path.join(nlc_dir, f"nlc_{prop}.txt"))
                g["value"] = v[:, 1].copy()
                if v.shape[1] > 2:
                    g["stderr"] = v[:, 2].copy()
            if f"nlc_partial_sums_{prop}_stderr.txt" in files:
                g["partial_stderr"] = _table(os.path.join(nlc_dir, f"nlc_partial_sums_{prop}_stderr.txt"))[:, 1:].T.copy()
            if comp is not None:
                for s in ("euler", "wynn"):
                    if f"{prop}_{s}" in comp:
                        g[s] = np.asarray(comp[f"{prop}_{s}"])
            g["_attrs"] = {"trusted_T_min": trusted.get(prop, float("nan"))}
            tree[prop] = g
        return tree
    if any(f.endswith("_by_order.txt") for f in files):                           # triangular kernel
        tree["_attrs"] = {"kernel": "triangular", "converted_from": "text"}
        for prop in _TRI_PROPS:
            if f"nlc_{prop}_by_order.txt" not in files:
                continue
            a = _table(os.path.join(nlc_dir, f"nlc_{prop}_by_order.txt"))
            tree["T"] = a[:, 0]
            tree["orders"] = np.arange(a.shape[1] - 1, dtype=int)
            g = {"partial": a[:, 1:].T.copy()}
            if f"nlc_{prop}.txt" in files:
                g["value"] = _table(os.path.join(nlc_dir, f"nlc_{prop}.txt"))[:, 1].copy()
            tree[prop] = g
        if "nlc_specific_heat_direct.txt" in files and "specific_heat" in tree:
            tree["specific_heat"]["direct"] = _table(os.path.join(nlc_dir, "nlc_specific_heat_direct.txt"))[:, 1]
        return tree
    raise ValueError(f"{nlc_dir}: no NLCE summation tables (nlc_partial_sums_*.txt or nlc_*_by_order.txt)")


def _spin_model_tree(path: str) -> tuple:
    with open(path) as f:
        res = json.load(f)
    tree = {"_attrs": {"kernel": "spin_model", "converted_from": "nlce_spin_model.json"}}
    if "partial_sums" in res:
        tree["T"] = np.asarray(res["T"], dtype=float)
        tree["orders"] = np.asarray(res["orders"], dtype=int)
        for p, S in res["partial_sums"].items():
            tree[p] = {"partial": np.asarray(S), "euler": np.asarray(res["euler"][p]),
                       "wynn": np.asarray(res["wynn"][p])}
    return tree, res


def find_runs(root: str) -> list:
    """[(run folder, order, results folder or json file)] of every old run below ``root``, sorted."""
    out = []
    for d, dirs, files in os.walk(root):
        for sub in dirs:
            m = _ORDER_DIR.match(sub)
            if m:
                out.append((d, int(m.group(1)), os.path.join(d, sub)))
        if "nlce_spin_model.json" in files:
            out.append((d, 0, os.path.join(d, "nlce_spin_model.json")))
        # do not descend into the intermediates of a run
        dirs[:] = [x for x in dirs if not x.startswith(("clusters_order_", "hamiltonians_order_",
                                                        "ed_results_order_", "nlc_results_order_"))]
    return sorted(out)


def convert(root: str, out: str, log=print) -> dict:
    """Convert every old run below ``root`` into points of ``out``; returns counts."""
    root = os.path.abspath(root)
    rf = ResultsFile(out, "converted", {"converted_from": root}, log=log)
    done = rf.finished()
    n = {"runs": 0, "written": 0, "skipped": 0, "failed": 0}
    for row, (run_dir, order, src) in enumerate(find_runs(root), 1):
        n["runs"] += 1
        rel = os.path.relpath(run_dir, root)
        params = {"source": rel, "order": order}
        key = point_key(params)
        if key in done:
            n["skipped"] += 1
            continue
        try:
            set_name, extra = None, {}
            if src.endswith(".json"):
                data, res = _spin_model_tree(src)
                if res.get("clusters"):
                    sig = {"content_sha256": hashlib.sha256(json.dumps(res["clusters"], sort_keys=True)
                                                            .encode()).hexdigest()}
                    set_name = rf.add_cluster_set(sig, [("clusters.json", json.dumps(res["clusters"]))])
                extra["run_info"] = {k: v for k, v in res.items()
                                     if k not in ("T", "partial_sums", "euler", "wynn", "clusters")}
            else:
                data = read_tree(src)
                info = os.path.join(run_dir, f"clusters_order_{order}", f"cluster_info_order_{order}")
                if os.path.isdir(info):
                    files = cluster_dir_files(info)
                    sig = {"content_sha256": hashlib.sha256(json.dumps(files).encode()).hexdigest()}
                    set_name = rf.add_cluster_set(sig, files)
            rf.write_point(key, params=params, args={}, data=data, row=row, cluster_set=set_name,
                           extra_attrs=extra)
            n["written"] += 1
        except (OSError, ValueError, KeyError, IndexError) as exc:
            n["failed"] += 1
            log(f"skipped {rel} (order {order}): {type(exc).__name__}: {exc}")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m qed_nlce.convert", description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="Folder holding old run folders (searched recursively)")
    ap.add_argument("--out", required=True, help="nlce.h5 file to create or extend")
    a = ap.parse_args(argv)
    n = convert(a.root, a.out)
    print(f"{n['runs']} old runs found: {n['written']} written, {n['skipped']} already in {a.out}, "
          f"{n['failed']} unreadable")
    return 1 if n["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
