"""One run, one file: the results of a ``qed-nlce`` run live in ``nlce.h5``, its log in ``nlce.log``.

Every run writes exactly these two files to its output folder (``--base_dir``), however many parameter points it
computes. Intermediate files (cluster lists, cluster Hamiltonians, per-cluster ED results) go to a temporary folder
that is removed when the run ends (kept only when a point fails, for debugging).

Layout of ``nlce.h5`` (format ``qed_nlce.nlce/1``)::

    /                       attrs: format, kind ("geometry" or "spin_model"), geometry, pipeline, created,
                            t3_commit, t2 (JSON: the QED_Spin build the run imported)
    /clusters/<k>           one dataset per cluster set, written once: the files of the cluster list
                            (fields name, text); attrs: signature (JSON), n_clusters
    /points/<NNNNNN>        one group per parameter point, in the order the points finished
        attrs               key, params (JSON: the model parameters), args (JSON: every run argument),
                            row (row of the parameter table, 0 for a single point), cluster_set, t3_commit,
                            complete (1 once the group is fully written), seconds, finished
        T                   temperature grid
        orders              expansion orders of the partial sums
        <prop>/partial      [order, T] bare partial sums S_n
        <prop>/value        [T] the resummed curve (attr method)
        <prop>/euler, <prop>/wynn       [T] Euler and Wynn estimates (pyrochlore and --model runs)
        <prop>/stderr, <prop>/partial_stderr   standard errors (stochastic or disorder runs only)

``<prop>`` is energy, specific_heat, entropy, free_energy and any ``--observables``; all per site.

Read it with :func:`load`::

    import qed_nlce
    run = qed_nlce.load("out/nlce.h5")          # or the folder "out"
    p = run.find(Jzz=1.0, h=0.5)                # one point, by its model parameters
    p["T"], p["specific_heat"]["value"], p["specific_heat"]["partial"][-1]

A point's ``key`` is a hash of every argument that changes its numbers (not the cores, cache or output folder):
a rerun with the same output skips points whose key is already complete, so an interrupted grid resumes.
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

__all__ = ["FORMAT", "H5_NAME", "LOG_NAME", "EXECUTION_ARGS", "ResultsFile", "NLCERun", "load", "load_point",
           "point_key",
           "t3_commit", "t2_snapshot", "jsonable"]

FORMAT = "qed_nlce.nlce/1"
H5_NAME = "nlce.h5"
LOG_NAME = "nlce.log"

# Arguments that choose how or where a run executes, not what it computes: left out of a point's key, so a
# resubmission with other cores, cache or device still recognizes its finished points.
EXECUTION_ARGS = frozenset({
    "base_dir", "points", "list", "parallel", "num_cores", "ed_parallel_workers", "mpi", "cache_dir", "no_cache",
    "device", "visualize_clusters", "visualize", "ed_executable", "no_in_process", "in_process",
    "auto_in_process", "workers", "threads", "cache_stats", "cache_prune", "cache_clear", "cache_max_age_days",
    "cache_max_gb", "cache_max_entries", "cache_dry_run",
})


@functools.lru_cache(maxsize=None)
def t3_commit() -> str:
    """Commit of this QED_NLCE_Spin copy: the ``T3_COMMIT`` file of an export, else ``git rev-parse``."""
    root = Path(__file__).resolve().parents[1]
    f = root / "T3_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (r.stdout.strip() or "unknown") + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):  # git missing, or slower than the timeout
        return "unknown"


def t2_snapshot() -> dict:
    """The QED_Spin build this process imports (version, commit when the build records it, location)."""
    info = {"qed_core_dir": os.environ.get("QED_CORE_DIR", "")}
    try:
        import qed
        info["qed_version"] = str(getattr(qed, "__version__", "unknown"))
        info["qed_path"] = os.path.dirname(os.path.abspath(qed.__file__))
        try:
            from qed._support import commit as _commit
            info["qed_commit"] = str(_commit())
        except Exception as exc:
            info["qed_commit_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - environment dependent
        info["qed_error"] = f"{type(exc).__name__}: {exc}"
    return info


def jsonable(x):
    """JSON form of an argument value (numpy scalars and arrays, tuples, paths)."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray, tuple, list)):
        return [jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return str(x)


def _dumps(d) -> str:
    return json.dumps(jsonable(d), sort_keys=True)


def point_key(args: dict) -> str:
    """Hash of every argument that changes a point's numbers (all but :data:`EXECUTION_ARGS`)."""
    d = {k: v for k, v in args.items() if k not in EXECUTION_ARGS}
    return hashlib.sha256(_dumps(d).encode()).hexdigest()[:24]


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _h5():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - h5py is a dependency
        raise RuntimeError("h5py is required to write and read nlce.h5") from exc
    return h5py


def _write_tree(group, tree: dict) -> None:
    """Datasets and subgroups from a nested dict; the key ``_attrs`` holds the group's attributes."""
    for k, v in tree.items():
        if k == "_attrs":
            for a, av in v.items():
                group.attrs[a] = _attr_value(av)
        elif isinstance(v, dict):
            _write_tree(group.create_group(k), v)
        elif isinstance(v, str):
            group.create_dataset(k, data=v, dtype=_h5().string_dtype())
        elif v is not None:
            group.create_dataset(k, data=np.asarray(v))


def _attr_value(v):
    if v is None:
        return "none"
    if isinstance(v, (dict, list, tuple)):
        return _dumps(v)
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return v


def _decode(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    return v


def _read_tree(group) -> dict:
    out = {}
    for k, v in group.items():
        if hasattr(v, "keys"):
            out[k] = _read_tree(v)
        else:
            a = v[()]
            out[k] = a.decode() if isinstance(a, bytes) else a
    attrs = {k: _decode(v) for k, v in group.attrs.items()}
    if attrs:
        out["attrs"] = attrs
    return out


class ResultsFile:
    """Writer of ``nlce.h5``. The file is opened only while a point or cluster set is written, so an
    interrupted run leaves a readable file; a point group counts only once its ``complete`` attribute is set."""

    def __init__(self, path: str, kind: str, attrs: Optional[dict] = None, log=None):
        self.path = os.path.abspath(path)
        self.log = log or (lambda s: None)
        h5py = _h5()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        attrs = dict(attrs or {})
        with h5py.File(self.path, "a") as f:
            if "format" not in f.attrs:
                f.attrs["format"] = FORMAT
                f.attrs["kind"] = kind
                f.attrs["created"] = _now()
                f.attrs["t3_commit"] = t3_commit()
                f.attrs["t2"] = _dumps(t2_snapshot())
                for k, v in attrs.items():
                    f.attrs[k] = _attr_value(v)
            else:
                fmt, have = _decode(f.attrs["format"]), _decode(f.attrs.get("kind", ""))
                if fmt != FORMAT:
                    raise ValueError(f"{self.path} is not a {FORMAT} file (format {fmt!r})")
                if have != kind:
                    raise ValueError(f"{self.path} holds a {have!r} run, not {kind!r}: use another output folder")
                for k in ("geometry", "pipeline"):
                    if k in attrs and k in f.attrs and _decode(f.attrs[k]) != attrs[k]:
                        raise ValueError(f"{self.path} holds a {_decode(f.attrs[k])!r} run, not {attrs[k]!r}: "
                                         "use another output folder")
                if _decode(f.attrs["t3_commit"]) != t3_commit():
                    self.log(f"note: {self.path} was created by QED_NLCE_Spin {_decode(f.attrs['t3_commit'])}; "
                             f"points added now record {t3_commit()}")
            pts = f.require_group("points")
            f.require_group("clusters")
            stale = [n for n, g in pts.items() if not g.attrs.get("complete", 0)]
            for n in stale:
                del pts[n]
                self.log(f"removed the unfinished point group /points/{n} (it is recomputed)")

    # ------------------------------------------------------------------ points

    def finished(self) -> dict:
        """{key: group name} of the complete points."""
        with _h5().File(self.path, "r") as f:
            return {_decode(g.attrs["key"]): n for n, g in f["points"].items() if g.attrs.get("complete", 0)}

    def write_point(self, key: str, *, params: dict, args: dict, data: dict, row: int = 0,
                    cluster_set: Optional[str] = None, seconds: Optional[float] = None,
                    extra_attrs: Optional[dict] = None) -> str:
        """Write one point group (``data``: nested dict of arrays, see the module docstring); returns its name."""
        with _h5().File(self.path, "a") as f:
            pts = f["points"]
            name = f"{(max((int(n) for n in pts), default=-1) + 1):06d}"
            g = pts.create_group(name)
            _write_tree(g, data)
            g.attrs["key"] = key
            g.attrs["params"] = _dumps(params)
            g.attrs["args"] = _dumps(args)
            g.attrs["row"] = int(row)
            g.attrs["cluster_set"] = cluster_set or ""
            g.attrs["t3_commit"] = t3_commit()
            for k, v in (extra_attrs or {}).items():
                g.attrs[k] = _attr_value(v)
            g.attrs["seconds"] = float(seconds) if seconds is not None else float("nan")
            g.attrs["finished"] = _now()
            g.attrs["complete"] = 1
            f.flush()
        return name

    # ------------------------------------------------------------ cluster sets

    def cluster_set(self, signature: dict) -> Optional[str]:
        """Name of the stored cluster set with this signature, or None."""
        sig = _dumps(signature)
        with _h5().File(self.path, "r") as f:
            for n, d in f["clusters"].items():
                if _decode(d.attrs.get("signature", "")) == sig:
                    return n
        return None

    def add_cluster_set(self, signature: dict, files: list) -> str:
        """Store a cluster list once: ``files`` is [(file name, text)]. Returns the set's name."""
        h5py = _h5()
        have = self.cluster_set(signature)
        if have is not None:
            return have
        dt = np.dtype([("name", h5py.string_dtype()), ("text", h5py.string_dtype())])
        arr = np.array([(n, t) for n, t in files], dtype=dt)
        n_clusters = sum(1 for n, _ in files if n.startswith("cluster_"))
        with h5py.File(self.path, "a") as f:
            name = str(len(f["clusters"]))
            d = f["clusters"].create_dataset(name, data=arr)
            d.attrs["signature"] = _dumps(signature)
            d.attrs["n_clusters"] = int(n_clusters)
            f.flush()
        return name

    def cluster_files(self, name: str) -> list:
        """[(file name, text)] of a stored cluster set."""
        with _h5().File(self.path, "r") as f:
            return [(_decode(r["name"]), _decode(r["text"])) for r in f["clusters"][name][()]]


# ---------------------------------------------------------------------------------------------- reading


def _match(have, want, rtol=1e-12, atol=1e-14) -> bool:
    if isinstance(want, str) or isinstance(have, str) or have is None or want is None:
        return have == want
    if isinstance(want, bool) or isinstance(have, bool):
        return bool(have) == bool(want)
    try:
        a, b = np.asarray(have, dtype=float), np.asarray(want, dtype=float)
    except (TypeError, ValueError):
        return have == want
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol))


class NLCERun:
    """The contents of one ``nlce.h5``: ``meta`` (file attributes), ``clusters`` ({set name: {"signature",
    "files"}}) and ``points`` (list of dicts, one per point, in the file's order). Each point holds ``name``,
    ``key``, ``params``, ``args``, ``row``, ``cluster_set``, ``t3_commit``, ``seconds``, ``T``, ``orders`` and one
    dict per property with its arrays (``partial``, ``value``, ``euler``, ``wynn``, ...; ``attrs`` such as
    ``method``)."""

    def __init__(self, path: str, meta: dict, clusters: dict, points: list):
        self.path, self.meta, self.clusters, self.points = path, meta, clusters, points

    def __len__(self):
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def __getitem__(self, i):
        return self.points[i]

    def where(self, **params) -> list:
        """Points whose model parameters equal ``params`` (floats to 1e-12 relative)."""
        return [p for p in self.points
                if all(k in p["params"] and _match(p["params"][k], v) for k, v in params.items())]

    def find(self, **params) -> dict:
        """The one point with these model parameters (KeyError if none or several)."""
        hits = self.where(**params)
        if len(hits) != 1:
            raise KeyError(f"{len(hits)} points of {self.path} match {params}")
        return hits[0]

    def table(self, prop: str, what: str = "value") -> np.ndarray:
        """[point, T] array of ``prop``/``what`` over all points (they must share the temperature grid)."""
        return np.array([p[prop][what] for p in self.points])

    def __repr__(self):
        return f"NLCERun({self.path!r}, {len(self.points)} points, t3_commit={self.meta.get('t3_commit')!r})"


def _point(n, g) -> dict:
    tree = _read_tree(g)
    attrs = tree.pop("attrs", {})
    pt = {"name": n}
    for k in ("key", "row", "cluster_set", "t3_commit", "seconds", "finished"):
        if k in attrs:
            pt[k] = attrs.pop(k)
    pt["params"] = json.loads(attrs.pop("params", "{}"))
    pt["args"] = json.loads(attrs.pop("args", "{}"))
    attrs.pop("complete", None)
    pt["attrs"] = attrs
    pt.update(tree)
    return pt


def _h5_path(path) -> str:
    p = os.fspath(path)
    return os.path.join(p, H5_NAME) if os.path.isdir(p) else p


def load_point(path, match=None, **params) -> dict:
    """The newest complete point of a ``nlce.h5`` whose model parameters equal ``params`` (floats to 1e-12
    relative) and satisfy ``match(params) -> bool`` when given; reads only that point. KeyError if none."""
    p = _h5_path(path)
    with _h5().File(p, "r") as f:
        pts = f.get("points", {})
        for n in sorted(pts, reverse=True):
            g = pts[n]
            if not g.attrs.get("complete", 0):
                continue
            have = json.loads(_decode(g.attrs.get("params", "{}")))
            if all(k in have and _match(have[k], v) for k, v in params.items()) and (match is None or match(have)):
                return _point(n, g)
    raise KeyError(f"no point of {p} matches {params}")


def load(path) -> NLCERun:
    """Read a ``nlce.h5`` (or the folder holding one) into numpy arrays: see :class:`NLCERun`."""
    p = _h5_path(path)
    h5py = _h5()
    with h5py.File(p, "r") as f:
        meta = {k: _decode(v) for k, v in f.attrs.items()}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{p} is not a {FORMAT} file (format {meta.get('format')!r})")
        if "t2" in meta:
            meta["t2"] = json.loads(meta["t2"])
        clusters = {}
        for n, d in f.get("clusters", {}).items():
            clusters[n] = {"signature": json.loads(_decode(d.attrs["signature"])),
                           "files": {_decode(r["name"]): _decode(r["text"]) for r in d[()]}}
        points = [_point(n, g) for n, g in f.get("points", {}).items() if g.attrs.get("complete", 0)]
    return NLCERun(p, meta, clusters, points)


CLUSTER_FILE_SUFFIXES = (".dat", ".txt", ".json")


def cluster_dir_files(cluster_info_dir: str) -> list:
    """[(name, text)] of the cluster list in a generator's folder: its non-hidden ``.dat``, ``.txt`` and
    ``.json`` files (cluster files and the subcluster table; no images), sorted by name."""
    out = []
    for n in sorted(os.listdir(cluster_info_dir)):
        full = os.path.join(cluster_info_dir, n)
        if n.startswith(".") or not n.endswith(CLUSTER_FILE_SUFFIXES) or not os.path.isfile(full):
            continue
        with open(full, encoding="utf-8", errors="replace") as fh:
            out.append((n, fh.read()))
    return out


def write_cluster_dir(files: Iterable, cluster_info_dir: str) -> None:
    """Recreate a cluster-list folder from stored (name, text) pairs."""
    os.makedirs(cluster_info_dir, exist_ok=True)
    for n, text in files:
        if os.sep in n or n.startswith("."):
            raise ValueError(f"bad stored cluster file name {n!r}")
        with open(os.path.join(cluster_info_dir, n), "w", encoding="utf-8") as fh:
            fh.write(text)
