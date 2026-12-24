"""Shared by the fit drivers: read the point a ``qed-nlce`` command line computed from its ``nlce.h5``, and
refuse an ED method that ``qed-nlce`` would not use.

The fit drivers run ``qed-nlce`` as a subprocess, one parameter point per call, into one output folder, so its
``nlce.h5`` collects every point a fit evaluated and later calls reuse the stored cluster list. This finds the
newest point whose model parameters equal the values on the command line.
"""
from __future__ import annotations

import json

import numpy as np

from ..results import load_point

__all__ = ["NumpyJSONEncoder", "command_options", "read_point", "read_curve", "require_full_ed"]


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle NumPy data types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def require_full_ed(method, option: str) -> None:
    """Raise ValueError unless ``method`` is FULL. ``qed-nlce`` diagonalizes every cluster in full whatever its
    ``--method`` says (the value only enters the cache and point keys), so any other method would be replaced
    without a word."""
    if str(method).upper() != "FULL":
        raise ValueError(f"refused: {option} {method!r}: every qed-nlce run diagonalizes each cluster in full "
                         "(there is no other solver), so this method would not be used; give FULL or leave it out")


def command_options(cmd) -> dict:
    """{option name: [values]} of a command line (``--name=value`` and ``--name v1 v2`` forms; flags -> [])."""
    opts, key = {}, None
    for tok in cmd:
        tok = str(tok)
        if tok.startswith("--"):
            name, eq, val = tok[2:].partition("=")
            key = name
            opts[name] = [val] if eq else []
        elif key is not None:
            opts[key].append(tok)
    return opts


def _same(have, given) -> bool:
    if not given:                                    # a flag
        return bool(have)
    try:
        want = np.array([float(x) for x in given])
        return bool(np.allclose(np.atleast_1d(np.asarray(have, dtype=float)), want, rtol=1e-12, atol=1e-14))
    except (TypeError, ValueError):
        return str(have) == given[0]


def read_point(base_dir, cmd) -> dict:
    """The newest point of ``base_dir/nlce.h5`` whose model parameters match the command line ``cmd``."""
    opts = command_options(cmd)
    return load_point(base_dir, match=lambda params: all(_same(v, opts[k]) for k, v in params.items() if k in opts))


def read_curve(base_dir, cmd, prop: str = "specific_heat"):
    """(T, resummed curve of ``prop``) of the point ``cmd`` computed."""
    p = read_point(base_dir, cmd)
    return np.asarray(p["T"]), np.asarray(p[prop]["value"])
