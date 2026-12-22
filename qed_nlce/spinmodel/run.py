"""NLCE of any spin-1/2 lattice model given as a ``spin_model/1`` lattice-form file.

    qed-nlce --model model.json --expansion site|bond|<bond or plaquette types> --max_order N [--base_dir DIR]

Steps: read the file (:mod:`.lattice`), enumerate the distinct clusters with their lattice constants and
subclusters (:mod:`.clusters`), diagonalize every cluster completely with QED_Spin (``qed.from_spin_model`` reads the
cluster's explicit document, ``qed.spectrum`` solves it with the symmetries ``qed.find_symmetries`` resolves, through
:mod:`qed_nlce.ed.engine`), and sum. For every cluster c and property P (energy E, specific heat C, entropy S,
free energy F, cluster totals, k_B = 1)

    W(c) = P(c) - sum_s Y_cs W(s),        S_n = sum_{order(c) <= n} L(c) W(c)

with Y_cs the number of embeddings of subcluster s in c and L(c) the embeddings of c per lattice site; S_n is the
per-site property at order n. Temperatures are in the file's energy unit. The constant energy shift of the file
(per unit cell) is added to E and F per site.

Output in ``--base_dir``: ``nlce.h5`` and ``nlce.log``, nothing else (:mod:`qed_nlce.results`). The run is one
point of ``nlce.h5``: temperature grid, partial sums, Euler and Wynn estimates of E, C, S, F, and the model and
provenance (attribute ``run_info``); the cluster table is stored once as cluster set ``clusters.json``. A rerun with
the same file, expansion, order and grid into the same folder finds the point and does nothing.

``qed-nlce --model FILE --support [--expansion EXP] [--max_order N]`` prints the ``support/1`` answer instead
(:mod:`.support`): whether this code can run the file, from the same reading and refusals as a run.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

from .clusters import enumerate_clusters
from .lattice import LatticeModel, RefusedModel
from ..results import t3_commit  # noqa: F401  (re-exported: callers import it from here)

__all__ = ["main", "run", "cluster_document", "t3_commit", "read_document", "lattice_and_clusters",
           "qed_unavailable"]

PROPS = ("energy", "specific_heat", "entropy", "free_energy")
FORMAT = "qed_nlce.spin_model_nlce/1"


def read_document(src) -> dict:
    """The model document from a file path, a JSON string or a dict; an unreadable source is refused."""
    if isinstance(src, dict):
        return src
    if isinstance(src, (str, os.PathLike)):
        s = os.fspath(src)
        try:
            if s.lstrip().startswith("{"):
                return json.loads(s)
            with open(s) as f:
                return json.load(f)
        except (OSError, ValueError) as exc:
            raise RefusedModel(f"cannot read the model file {s}: {exc}") from exc
    raise RefusedModel(f"the model is a spin_model/1 file, JSON string or document, not a {type(src).__name__}")


def lattice_and_clusters(doc: dict, expansion: str, max_order: int | None, log=None):
    """(LatticeModel, ClusterSet or None): the reading and the enumeration shared by :func:`run` and the support
    answer, so the two refuse the same models with the same reason (:class:`RefusedModel`)."""
    model = LatticeModel.from_document(doc, expansion)
    cset = enumerate_clusters(model, max_order, log=log) if max_order is not None else None
    return model, cset


def qed_unavailable() -> str | None:
    """Why the cluster diagonalizations cannot run in this environment (QED_Spin does not import, or is older than
    ``qed.from_spin_model``, which reads the cluster Hamiltonians), or None."""
    try:
        import qed
    except Exception as exc:  # ImportError, or a broken build
        return (f"qed-nlce --model needs QED_Spin (import qed) for the cluster diagonalizations, and it does not "
                f"import here: {type(exc).__name__}: {exc}")
    # by name, not by version: builds that report 0.7.1 exist with and without it
    if not hasattr(qed, "from_spin_model"):
        return ("qed-nlce --model needs QED_Spin 0.8.0 or newer (qed.from_spin_model, which reads the cluster "
                f"Hamiltonians); this one is qed {getattr(qed, '__version__', '?')} without it")
    return None


def cluster_document(n_sites: int, products, name: str = "", energy_unit: str = "") -> dict:
    """The explicit-form ``spin_model/1`` document of one cluster Hamiltonian."""
    return {"format": "spin_model/1", "name": name, "energy_unit": energy_unit, "N": int(n_sites), "S": 0.5,
            "terms": [{"c": [float(c.real), float(c.imag)], "ops": [[o, int(i)] for o, i in ops]}
                      for c, ops in products]}


def _cluster_thermo(task):
    """Worker: (cid, n_sites, products, T, device, point_group) -> (cid, {prop: array}, info)."""
    cid, n, products, T, device, point_group = task
    from ..run.NLC_sum import spectrum_thermodynamics
    t0 = time.monotonic()
    if not products:
        evals = np.zeros(1 << n)
        info = {"solver": "none (no terms)"}
    else:
        import qed
        from ..ed import engine
        m = qed.from_spin_model(cluster_document(n, products))      # m.H holds the document's constant, if any
        cs = engine.resolve_cluster_symmetry(m.H)
        evals = engine.full_spectrum(m.H, cs, device=device, point_group=point_group,
                                     log_tag=f"cluster {cid}", verbose=False)
        info = {"solver": "qed.spectrum", "abelian": cs.abelian_size, "residues": cs.num_residues,
                "sz_conserved": cs.sz_conserved, "hash": m.hash}
    out = spectrum_thermodynamics(evals, T)
    info["seconds"] = round(time.monotonic() - t0, 3)
    info["e0"] = float(np.min(evals))
    return cid, out, info


def run(doc: dict, expansion: str, max_order: int, T, *, device: str = "cpu", point_group: str = "auto",
        workers: int = 1, threads: int | None = None, euler_terms: int = 3, wynn_cycles: int = 2,
        resum_min_order: int | None = None, enumerate_only: bool = False, log=print) -> dict:
    """The NLCE of ``doc`` (module docstring); returns the result dictionary written to the JSON file."""
    from ..core.resummation import euler_sum, wynn_epsilon

    t_start = time.monotonic()
    model, cset = lattice_and_clusters(doc, expansion, max_order, log=log)
    orders = sorted({c.order for c in cset.clusters})
    res = {
        "format": FORMAT,
        "model": model.info,
        "expansion": expansion,
        "max_order": max_order,
        "orders": orders,
        "t3_commit": t3_commit(),
        "constant_per_site": model.constant_per_site,
        "embeddings_per_cell": {str(k): v for k, v in cset.embeddings_per_order.items()},
        "clusters": cset.table(),
    }
    log(f"{len(cset.clusters)} distinct clusters, orders {orders[0]}..{orders[-1]}, largest "
        f"{max(c.n_sites for c in cset.clusters)} sites ({time.monotonic() - t_start:.1f} s)")
    if enumerate_only:
        return res

    T = np.asarray(T, dtype=float)
    why = qed_unavailable()
    if why:  # pragma: no cover - environment dependent
        raise ImportError(why)
    import qed
    res["qed_version"] = getattr(qed, "__version__", "unknown")
    tasks = [(c.cid, c.n_sites, c.products, T, device, point_group) for c in cset.clusters]
    tasks.sort(key=lambda t: -t[1])
    P, infos = {}, {}
    if workers > 1:
        from ..core.workers import spawn_pool
        thr = threads or max(1, (os.cpu_count() or 1) // workers)
        with spawn_pool(workers, thr) as ex:
            for cid, out, info in ex.map(_cluster_thermo, tasks):
                P[cid], infos[cid] = out, info
    else:
        for t in tasks:
            cid, out, info = _cluster_thermo(t)
            P[cid], infos[cid] = out, info
    for row in res["clusters"]:
        row.update(infos[row["id"]])

    # weights, in order of increasing cluster order
    W = {}
    for c in sorted(cset.clusters, key=lambda c: (c.order, c.cid)):
        W[c.cid] = {p: P[c.cid][p] - sum(n * W[s][p] for s, n in c.sub.items()) for p in PROPS}
    partial = {}
    for p in PROPS:
        rows, acc = [], np.zeros_like(T)
        for o in orders:
            acc = acc + sum(c.L * W[c.cid][p] for c in cset.clusters if c.order == o)
            rows.append(acc.copy())
        S = np.array(rows)
        if p in ("energy", "free_energy"):
            S = S + model.constant_per_site
        partial[p] = S
    lo = resum_min_order if resum_min_order is not None else (1 if orders[0] == 0 else orders[0])
    seq = {p: partial[p][[k for k, o in enumerate(orders) if o >= lo]] for p in PROPS}
    res["T"] = T.tolist()
    res["partial_sums"] = {p: partial[p].tolist() for p in PROPS}
    res["euler"] = {p: euler_sum(seq[p], euler_terms).tolist() for p in PROPS}
    res["wynn"] = {p: wynn_epsilon(seq[p], wynn_cycles).tolist() for p in PROPS}
    res["resummation"] = {"min_order": lo, "euler_terms": euler_terms, "wynn_cycles": wynn_cycles}
    res["seconds"] = round(time.monotonic() - t_start, 2)
    return res


ARRAY_KEYS = ("T", "partial_sums", "euler", "wynn", "clusters")


def write_outputs(res: dict, base_dir: str, key: str, args: dict, log=print) -> None:
    """Store a :func:`run` result in ``<base_dir>/nlce.h5``: the cluster table once, and one point (unless the run
    only enumerated)."""
    from ..results import H5_NAME, ResultsFile
    rf = ResultsFile(os.path.join(base_dir, H5_NAME), "spin_model", {"expansion": res["expansion"]}, log=log)
    sig = {"expansion": res["expansion"], "max_order": res["max_order"],
           "document_sha256": res["model"].get("document_sha256", "")}
    set_name = rf.add_cluster_set(sig, [("clusters.json", json.dumps(res["clusters"], indent=0))])
    if "partial_sums" not in res:
        return
    data = {"T": np.asarray(res["T"], dtype=float), "orders": np.asarray(res["orders"], dtype=int),
            "_attrs": {"kernel": "spin_model"}}
    for p in PROPS:
        data[p] = {"partial": np.asarray(res["partial_sums"][p]), "euler": np.asarray(res["euler"][p]),
                   "wynn": np.asarray(res["wynn"][p])}
    params = {"model_file": res["model"].get("file", ""), "model_name": res["model"].get("name", ""),
              "expansion": res["expansion"], "document_sha256": res["model"].get("document_sha256", "")}
    info = {k: v for k, v in res.items() if k not in ARRAY_KEYS}
    rf.write_point(key, params=params, args=args, data=data, cluster_set=set_name,
                   seconds=res.get("seconds"), extra_attrs={"run_info": info})


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="qed-nlce --model",
        description="NLCE thermodynamics of any spin-1/2 lattice model in a spin_model/1 lattice-form file.")
    ap.add_argument("--model", "--spin_model", dest="model", required=True,
                    help="spin_model/1 file in the lattice form (its 'cluster' is ignored: the NLCE uses the "
                         "infinite lattice)")
    ap.add_argument("--expansion", default=None,
                    help="Required for a run. 'site' (clusters of sites), 'bond' (clusters of two-site bonds, order "
                         "0 = sites), or bond/plaquette type names of the file, comma separated (e.g. 'up,down' for "
                         "the tetrahedra of the pyrochlore lattice; order 0 = sites). With --support, default 'site'")
    ap.add_argument("--max_order", type=int, default=None,
                    help="Required for a run. Largest order: number of sites (site expansion) or of "
                         "bonds/plaquettes. With --support, optional: gives the cost (clusters, largest cluster)")
    ap.add_argument("--support", action="store_true",
                    help="Print the support/1 answer (JSON) for this file and exit 0: which tasks this code can do "
                         "with it, with which expansion, at what cost, and the reason for every refusal")
    ap.add_argument("--base_dir", default="./nlce_spin_model",
                    help="Output folder: receives nlce.h5 and nlce.log, nothing else")
    ap.add_argument("--temp_min", type=float, default=0.05)
    ap.add_argument("--temp_max", type=float, default=50.0)
    ap.add_argument("--temp_bins", type=int, default=100, help="Points on a log grid")
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--point_group", default="auto", choices=["auto", "off"])
    ap.add_argument("--workers", type=int, default=1, help="Clusters diagonalized at once (processes)")
    ap.add_argument("--threads", type=int, default=None, help="Threads per worker (default: cores / workers)")
    ap.add_argument("--euler_terms", type=int, default=3)
    ap.add_argument("--wynn_cycles", type=int, default=2)
    ap.add_argument("--resum_min_order", type=int, default=None)
    ap.add_argument("--enumerate_only", action="store_true",
                    help="Enumerate and store the cluster table only (no diagonalization)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.max_order is not None and args.max_order < 1:
        ap.error("--max_order must be at least 1")
    if args.support:
        from .support import support
        print(json.dumps(support(args.model, args.expansion, args.max_order), indent=1))
        return 0
    missing = [f for f, v in (("--expansion", args.expansion), ("--max_order", args.max_order)) if v is None]
    if missing:
        ap.error("the following arguments are required: " + ", ".join(missing))
    from ..core.io import setup_logging
    from ..results import LOG_NAME, H5_NAME, ResultsFile, point_key, jsonable
    base = os.path.abspath(args.base_dir)
    os.makedirs(base, exist_ok=True)
    setup_logging(os.path.join(base, LOG_NAME))
    logging.info("qed-nlce --model %s --expansion %s --max_order %d (QED_NLCE_Spin %s) -> %s", args.model,
                 args.expansion, args.max_order, t3_commit(), os.path.join(base, H5_NAME))
    T = np.logspace(np.log10(args.temp_min), np.log10(args.temp_max), args.temp_bins)
    try:
        doc = read_document(args.model)
    except RefusedModel as exc:
        logging.error("refused: %s", exc)
        print(f"qed-nlce: refused: {exc}", file=sys.stderr)
        return 2
    import hashlib
    arg_d = jsonable(vars(args))
    key = point_key({**arg_d, "model": hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()})
    h5 = os.path.join(base, H5_NAME)
    if not args.enumerate_only and os.path.exists(h5):
        done = ResultsFile(h5, "spin_model", {"expansion": args.expansion}, log=logging.info).finished()
        if key in done:
            logging.info("this run is already in %s (/points/%s); nothing to do", h5, done[key])
            return 0
    try:
        res = run(doc, args.expansion, args.max_order, T, device=args.device, point_group=args.point_group,
                  workers=args.workers, threads=args.threads, euler_terms=args.euler_terms,
                  wynn_cycles=args.wynn_cycles, resum_min_order=args.resum_min_order,
                  enumerate_only=args.enumerate_only, log=lambda s: logging.info(s))
    except RefusedModel as exc:
        logging.error("refused: %s", exc)
        print(f"qed-nlce: refused: {exc}", file=sys.stderr)
        return 2
    res["model"]["file"] = os.path.abspath(args.model)
    write_outputs(res, base, key, arg_d, log=logging.info)
    logging.info("wrote %s", h5)
    return 0
