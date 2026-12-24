"""``qed-nlce --method``: the values saved files and scripts use are accepted, and each keeps the ``nlce.h5`` point key
and the eigenvalue cache key it had in 1.0.0; every other value stops the run with an error naming the accepted ones.

The option changes no number (every cluster is diagonalized in full); it only enters the two saved keys, so it stays
for old command lines. Nothing is diagonalized here: the workflow is replaced by a stub that keeps the parsed
arguments. The last test pins the point key of a ``--model FILE`` run in the same way.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import sys

import pytest

from qed_nlce import cli
from qed_nlce.core.cache import EigenvalueCache
from qed_nlce.pipelines.full_ed import ED_METHODS
from qed_nlce.results import point_key
from qed_nlce.spinmodel.examples import square_heisenberg_document

BASES = {
    "pyrochlore": ["--geometry", "pyrochlore", "--max_order", "2", "--Jxx", "1", "--Jyy", "1", "--Jzz", "1",
                   "--thermo"],
    "triangular_triangle": ["--geometry", "triangular_triangle", "--max_order", "2", "--J1", "1", "--J2", "0.1",
                            "--thermo"],
}

# (point key, cache key digest with qed_api fixed, cache key method) of the command lines above at 1.0.0 (c9767c5),
# per --method value (None: the option left out). The cache key's qed_api field names the QED_Spin build, so it is fixed
# to "pinned" on both sides.
KEYS_1_0_0 = {
    ("pyrochlore", None): ("752049c6ded0c474883bbf59", "9d63ff6b7d11a4fad16e21f6260b3a60", "FULL"),
    ("pyrochlore", "FULL"): ("752049c6ded0c474883bbf59", "9d63ff6b7d11a4fad16e21f6260b3a60", "FULL"),
    ("pyrochlore", "FULL_SYMMETRIZED"): ("5496652074271ddbd7c7c818", "95df1a13df4847bd8662acd3e259268a",
                                         "FULL_SYMMETRIZED"),
    ("pyrochlore", "full"): ("3c329e1de31ac35f02829a5c", "9d63ff6b7d11a4fad16e21f6260b3a60", "FULL"),
    ("triangular_triangle", None): ("9e0c65113f1d7695567c6060", "e994ab6b374170e8d0625287723634ab", "FULL"),
    ("triangular_triangle", "FULL"): ("9e0c65113f1d7695567c6060", "e994ab6b374170e8d0625287723634ab", "FULL"),
    ("triangular_triangle", "FULL_SYMMETRIZED"): ("cda2faaeacf06a8b045f0eea", "2aefbe794496d9f12f431ee9d2d1be1f",
                                                  "FULL_SYMMETRIZED"),
    ("triangular_triangle", "full"): ("0e40fe689f1c09367228c2a7", "e994ab6b374170e8d0625287723634ab", "FULL"),
}

# Values other programs take, values of removed solvers, and near misses: all refused.
UNKNOWN = ["FOO", "LANCZOS", "FTLM", "FTLM_SZ_DECOMPOSED", "LTLM", "mTPQ", "cTPQ", "OSS", "FULL_GPU", "BLOCK_LANCZOS",
           "KRYLOV_SCHUR", "KPM_DOS", "HYBRID", "AUTO", "SCALAPACK", "", "FULLX", "FULL ", " FULL", "FULL_SYM"]


def _parse(argv, monkeypatch):
    seen = {}

    class Capture:
        def __init__(self, geometry, pipeline, args, points=None):
            seen.update(pipeline=pipeline, points=points)

        def run(self):
            return 0

    monkeypatch.setattr(cli, "NLCEWorkflow", Capture)
    assert cli.main(argv) == 0
    (pt,) = seen["points"]
    return seen["pipeline"], pt.args


def test_every_accepted_value_has_its_keys_pinned():
    """A value added to ED_METHODS needs its 1.0.0 keys (or a decision that it is new) in KEYS_1_0_0."""
    for geometry in BASES:
        for method in ED_METHODS:
            assert (geometry, method) in KEYS_1_0_0


@pytest.mark.parametrize("geometry,method", sorted(KEYS_1_0_0, key=str))
def test_accepted_value_keeps_its_point_and_cache_keys(geometry, method, tmp_path, monkeypatch):
    argv = BASES[geometry] + ([] if method is None else ["--method", method])
    pipeline, args = _parse(argv, monkeypatch)
    assert args.method == (method or "FULL")                   # the text as given: it is part of the point key
    ham = tmp_path / "ham"
    ham.mkdir()
    key = EigenvalueCache(str(tmp_path / "cache"), enabled=True).compute_key(
        geometry, str(ham), None, pipeline.make_ed_options(args, 4), num_sites=4)
    got = (point_key(vars(args)), dataclasses.replace(key, qed_api="pinned").digest(), key.method)
    assert got == KEYS_1_0_0[(geometry, method)]


@pytest.mark.parametrize("geometry", sorted(BASES))
@pytest.mark.parametrize("method", UNKNOWN)
def test_unknown_value_is_refused(geometry, method, monkeypatch, capsys):
    monkeypatch.setattr(cli, "NLCEWorkflow", None)             # a refused value must stop before any run
    with pytest.raises(SystemExit) as exc:
        cli.main(BASES[geometry] + ["--method", method])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--method" in err and ", ".join(ED_METHODS) in err, err


def _driver():
    return importlib.import_module("qed_nlce.run.nlce_triangular")


@pytest.mark.parametrize("method", [m for (g, m) in sorted(KEYS_1_0_0, key=str) if g == "triangular_triangle"])
def test_triangular_driver_keeps_the_keys(method, tmp_path, monkeypatch):
    """run/nlce_triangular.py (which the triangular fit runs by path) forwards the command line, --method included."""
    monkeypatch.setattr(sys, "path", list(sys.path))          # the driver puts a folder on sys.path at import
    legacy = BASES["triangular_triangle"][2:] + ([] if method is None else ["--method", method])
    pipeline, args = _parse(_driver()._translate_argv(legacy), monkeypatch)
    ham = tmp_path / "ham"
    ham.mkdir()
    key = EigenvalueCache(str(tmp_path / "cache"), enabled=True).compute_key(
        "triangular_triangle", str(ham), None, pipeline.make_ed_options(args, 4), num_sites=4)
    got = (point_key(vars(args)), dataclasses.replace(key, qed_api="pinned").digest(), key.method)
    assert got == KEYS_1_0_0[("triangular_triangle", method)]


@pytest.mark.parametrize("method", UNKNOWN)
def test_unknown_value_is_refused_through_the_triangular_driver(method, monkeypatch, capsys):
    """The driver once turned AUTO, KPM_DOS*, FTLM* and LTLM* into pipelines that no longer exist, so those were
    refused with an error about --pipeline; now every unknown value reaches the --method check."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(cli, "NLCEWorkflow", None)
    argv = _driver()._translate_argv(["--max_order", "2", "--J1", "1", "--thermo", "--method", method])
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--method" in err and ", ".join(ED_METHODS) in err, err


def test_model_file_run_keeps_its_point_key(tmp_path, monkeypatch):
    """The key covers the options that change numbers and the file's content, not its path. A changed key would make
    finished points of saved files run again. The run itself is replaced: nothing is enumerated or diagonalized."""
    model_run = importlib.import_module("qed_nlce.spinmodel.run")
    keys = []
    monkeypatch.setattr(model_run, "run", lambda *args, **options: {"model": {}})
    monkeypatch.setattr(model_run, "write_outputs", lambda res, base, key, args, log: keys.append(key))
    path = tmp_path / "square.json"
    path.write_text(json.dumps(square_heisenberg_document()))
    assert cli.main(["--model", str(path), "--expansion", "site", "--max_order", "4", "--temp_min", "0.1",
                     "--temp_max", "10", "--temp_bins", "50", "--base_dir", str(tmp_path / "run")]) == 0
    assert keys == ["e08dc24101b5a019a50c23d5"]
