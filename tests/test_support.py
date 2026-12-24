"""The ``support/1`` answer (``qed-nlce --model FILE --support``; qed_nlce.support): "can this code run this model?"

Checked on every example file of the ``spin_model`` package (13) and on crafted refusals:
* the document has the support/1 shape (schema, code, version, commit, model_hash, spin_model_version, the six
  tasks with can / engine / cost / reasons; a cost carries core_hours and memory_gb), and the model hash is the
  reference reader's;
* only ``thermodynamics`` can be true, the other tasks say "NLCE gives thermodynamics only";
* every "cannot" carries, word for word, the reason a real run prints when it refuses the same file with the same
  expansion (``qed-nlce: refused: ...``, exit status 2);
* every "can" is a run that succeeds at order 2 (needs QED_Spin), with the cluster count and largest cluster the
  answer gave as the cost.
Pure tests (spin_model and pynauty, no qed) take QED_Spin as importable, by replacing the environment check.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

import pytest

if os.environ.get("REQUIRE_SPIN_MODEL"):  # set in CI: a missing reader is an error, not a skip
    import spin_model  # noqa: F401
sm = pytest.importorskip("spin_model")
pytest.importorskip("pynauty")

import qed_nlce  # noqa: E402
from qed_nlce.cli import main as nlce_main  # noqa: E402
from qed_nlce.spinmodel.examples import triangular_document  # noqa: E402

support_mod = importlib.import_module("qed_nlce.spinmodel.support")
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
COST_KEYS = ("core_hours", "memory_gb", "max_order", "clusters", "largest_cluster_sites")
EXAMPLES = sm.examples.names()
SPIN_HALF = [n for n in EXAMPLES if all(sm.two_s(b.get("S", 0.5)) == 1
                                        for b in sm.examples.document(n)["lattice"]["basis"])]


def _non_hermitian():
    d = sm.examples.document("xxz_chain")
    d["terms"].append({"on": "nn", "ops": [["Sp", 0], ["Sz", 1]], "c": 0.3})
    return d


def _complex_constant():
    d = sm.examples.document("xxz_chain")
    d["constant"] = [0.0, 0.5]
    return d


# name -> (document or None for a missing file, expansion)
CRAFTED_REFUSALS = {
    "explicit_form": ({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"exchange": 1.0, "sites": [0, 1]}]},
                      "site"),
    "three_site_term_in_bond_expansion": (sm.examples.document("triangular_chirality"), "bond"),
    "J2_outside_the_triangles": (triangular_document(J1=1.0, J2=0.3), "up"),
    "unknown_expansion_type": (sm.examples.document("square_j1j2"), "plaquette"),
    "non_hermitian": (_non_hermitian(), "site"),
    "complex_constant": (_complex_constant(), "site"),
    "not_a_spin_model_document": ({"format": "something_else/2", "terms": []}, "site"),
    "missing_file": (None, "site"),
}
# (example, expansion) answered "can" besides the default site expansion
NAMED_EXPANSIONS = [("triangular_chirality", "up,down"), ("triangular_chirality", "site"),
                    ("square_ring_exchange", "sq"), ("square_j1j2", "bond"), ("honeycomb_khg", "x,y,z"),
                    ("pyrochlore_xxz_local", "bond")]


@pytest.fixture
def qed_ok(monkeypatch):
    """Pure tests: answer as if QED_Spin imports (the answer adds its reason when it does not)."""
    monkeypatch.setattr(support_mod, "qed_unavailable", lambda: None)


def _write(tmp_path, name, doc) -> str:
    if doc is None:
        return str(tmp_path / f"{name}_does_not_exist.json")
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps(doc))
    return str(f)


def _cli_support(capsys, path, expansion=None, max_order=None) -> dict:
    argv = ["--model", path, "--support"]
    if expansion is not None:
        argv += ["--expansion", expansion]
    if max_order is not None:
        argv += ["--max_order", str(max_order)]
    capsys.readouterr()
    assert nlce_main(argv) == 0
    return json.loads(capsys.readouterr().out)


def _cli_refusal(capsys, path, expansion, tmp_path) -> str:
    """The reason a run prints when it refuses (exit status 2). The refusals come before any diagonalization."""
    capsys.readouterr()
    rc = nlce_main(["--model", path, "--expansion", expansion, "--max_order", "2", "--temp_bins", "3",
                    "--base_dir", str(tmp_path / "refused_run")])
    err = capsys.readouterr().err
    assert rc == 2, err
    lines = [ln for ln in err.splitlines() if ln.startswith("qed-nlce: refused: ")]
    assert len(lines) == 1, err
    return lines[0][len("qed-nlce: refused: "):]


def check_cost(cost: dict) -> bool:
    """A support/1 cost: ``core_hours`` and ``memory_gb``, each a number >= 0 or null, are required (here both
    null: no estimate); this code adds ``max_order``, ``clusters`` and ``largest_cluster_sites``."""
    assert tuple(cost) == COST_KEYS
    for k in ("core_hours", "memory_gb"):
        assert cost[k] is None or (isinstance(cost[k], (int, float)) and not isinstance(cost[k], bool)
                                   and cost[k] >= 0), k
    assert cost["core_hours"] is None and cost["memory_gb"] is None
    assert all(isinstance(cost[k], int) and not isinstance(cost[k], bool) and cost[k] > 0 for k in COST_KEYS[2:])
    return True


def check_schema(ans: dict) -> None:
    """The support/1 shape (a fixed, code-independent answer format)."""
    json.loads(json.dumps(ans))
    assert set(ans) == {"schema", "code", "version", "commit", "model_hash", "spin_model_version", "tasks"}
    assert ans["schema"] == "support/1" and ans["code"] == "QED_NLCE_Spin"
    assert ans["version"] == qed_nlce.__version__ and isinstance(ans["commit"], str) and ans["commit"]
    assert ans["spin_model_version"] == sm.__version__
    assert ans["model_hash"] is None or re.fullmatch(r"[0-9a-f]{64}", ans["model_hash"])
    assert tuple(ans["tasks"]) == TASKS
    for name, t in ans["tasks"].items():
        assert {"can", "engine", "cost", "reasons"} <= set(t) <= {"can", "engine", "cost", "reasons",
                                                                 "approximation"}, name
        assert isinstance(t["can"], bool) and isinstance(t["reasons"], list)
        assert all(isinstance(r, str) and r for r in t["reasons"])
        if t["can"]:
            assert t["reasons"] == [] and t["engine"].startswith("nlce:") and t["approximation"]
            assert t["cost"] is None or check_cost(t["cost"])
        else:
            assert t["reasons"] and t["engine"] is None and t["cost"] is None and "approximation" not in t
        if name != "thermodynamics":
            assert not t["can"] and t["reasons"] == ["NLCE gives thermodynamics only"], name


# ------------------------------------------------------------------------------------------------- pure
def test_version_matches_pyproject():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert re.search(r'^version = "([^"]+)"', text, re.M).group(1) == qed_nlce.__version__


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_schema_hash_and_cost(name, qed_ok, capsys):
    path = str(sm.examples.path(name))
    ans = _cli_support(capsys, path, max_order=2)
    check_schema(ans)
    assert ans["model_hash"] == sm.load(path).hash
    th = ans["tasks"]["thermodynamics"]
    assert th["can"] == (name in SPIN_HALF)
    if th["can"]:
        assert th["engine"] == "nlce:site"
        from qed_nlce.spinmodel import run
        res = run(sm.examples.document(name), "site", 2, [1.0], enumerate_only=True, log=lambda s: None)
        assert th["cost"] == {"core_hours": None, "memory_gb": None, "max_order": 2, "clusters": len(res["clusters"]),
                              "largest_cluster_sites": max(c["n_sites"] for c in res["clusters"])}
        # no order, no cost
        assert _cli_support(capsys, path)["tasks"]["thermodynamics"]["cost"] is None


@pytest.mark.parametrize("name", [n for n in EXAMPLES if n not in SPIN_HALF] + sorted(CRAFTED_REFUSALS))
def test_every_cannot_gives_the_run_time_reason(name, qed_ok, capsys, tmp_path):
    doc, exp = CRAFTED_REFUSALS.get(name, (None, "site"))
    path = str(sm.examples.path(name)) if name in EXAMPLES else _write(tmp_path, name, doc)
    ans = _cli_support(capsys, path, expansion=exp, max_order=2)
    check_schema(ans)
    th = ans["tasks"]["thermodynamics"]
    assert not th["can"]
    assert th["reasons"] == [_cli_refusal(capsys, path, exp, tmp_path)]


def test_order_4_cost_has_the_support1_keys(qed_ok, capsys):
    """Regression: with --max_order the cost lacked core_hours and memory_gb, which support/1 requires."""
    path = str(sm.examples.path("square_j1j2"))
    ans = _cli_support(capsys, path, max_order=4)
    check_schema(ans)
    assert ans["tasks"]["thermodynamics"]["cost"] == {"core_hours": None, "memory_gb": None, "max_order": 4,
                                                      "clusters": 22, "largest_cluster_sites": 4}
    no_order = _cli_support(capsys, path)
    assert no_order["tasks"]["thermodynamics"]["cost"] is None
    ans["tasks"]["thermodynamics"]["cost"] = None
    assert ans == no_order


def test_refusal_reasons_name_the_obstacle(qed_ok, tmp_path):
    def reason(name):
        doc, exp = CRAFTED_REFUSALS[name]
        return support_mod.support(_write(tmp_path, name, doc), exp)["tasks"]["thermodynamics"]["reasons"][0]
    assert "lattice form" in reason("explicit_form")
    assert "cannot place a term on 3 sites" in reason("three_site_term_in_bond_expansion")
    assert "no 'up' instance" in reason("J2_outside_the_triangles")
    assert "not bond or plaquette types" in reason("unknown_expansion_type")
    assert "not Hermitian" in reason("non_hermitian")
    assert "cannot read the model file" in reason("missing_file")
    spin_one = support_mod.support(str(sm.examples.path("spin1_chain_d")))["tasks"]["thermodynamics"]
    assert "spin S = 1" in spin_one["reasons"][0] and "spin 1/2" in spin_one["reasons"][0]


def test_python_call_takes_a_path_a_string_or_a_document(qed_ok):
    path = sm.examples.path("xxz_chain")
    doc = sm.examples.document("xxz_chain")
    answers = [qed_nlce.support(path, max_order=3), qed_nlce.support(str(path), "site", 3),
               qed_nlce.support(json.dumps(doc), max_order=3), qed_nlce.support(copy.deepcopy(doc), max_order=3)]
    for a in answers:
        check_schema(a)
    assert all(a == answers[0] for a in answers)
    assert answers[0]["tasks"]["thermodynamics"]["cost"] == {"core_hours": None, "memory_gb": None, "max_order": 3,
                                                             "clusters": 3, "largest_cluster_sites": 3}
    tri = qed_nlce.support(sm.examples.document("triangular_chirality"), " up , down ")
    assert tri["tasks"]["thermodynamics"]["engine"] == "nlce:up,down"
    with pytest.raises(ValueError, match="max_order"):
        qed_nlce.support(doc, max_order=0)


def test_missing_qed_is_a_reason():
    ans = support_mod.support(sm.examples.document("xxz_chain"))
    why = support_mod.qed_unavailable()
    th = ans["tasks"]["thermodynamics"]
    assert th["can"] == (why is None)
    if why:
        assert th["reasons"] == [why]


def test_a_qed_without_the_model_file_reader_is_refused(monkeypatch):
    """QED_Spin before 0.8.0 has no ``qed.from_spin_model``: the answer is "cannot" and a run stops, both with the
    reason that names the version to install (some builds that report 0.7.1 have the function, so it is looked up)."""
    from qed_nlce.spinmodel import run
    old = types.ModuleType("qed")
    old.__version__ = "0.7.1"
    monkeypatch.setitem(sys.modules, "qed", old)
    doc = sm.examples.document("xxz_chain")
    th = support_mod.support(doc)["tasks"]["thermodynamics"]
    assert not th["can"] and len(th["reasons"]) == 1
    assert "QED_Spin 0.8.0 or newer" in th["reasons"][0] and "0.7.1" in th["reasons"][0]
    with pytest.raises(ImportError, match="QED_Spin 0.8.0 or newer"):
        run(doc, "site", 2, [1.0], log=lambda s: None)


def test_a_run_still_needs_expansion_and_order(tmp_path, capsys):
    path = str(sm.examples.path("xxz_chain"))
    with pytest.raises(SystemExit) as ei:
        nlce_main(["--model", path, "--max_order", "2", "--base_dir", str(tmp_path / "x")])
    assert ei.value.code == 2 and "--expansion" in capsys.readouterr().err
    with pytest.raises(SystemExit) as ei:
        nlce_main(["--model", path, "--expansion", "site", "--base_dir", str(tmp_path / "x")])
    assert ei.value.code == 2 and "--max_order" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------- with qed
@pytest.mark.parametrize("name,expansion", [(n, None) for n in SPIN_HALF] + NAMED_EXPANSIONS)
def test_every_can_is_a_successful_order_2_run(name, expansion, capsys, tmp_path):
    pytest.importorskip("qed")
    path = str(sm.examples.path(name))
    ans = _cli_support(capsys, path, expansion=expansion, max_order=2)
    check_schema(ans)
    th = ans["tasks"]["thermodynamics"]
    assert th["can"], th["reasons"]
    exp = th["engine"].split(":", 1)[1]
    assert exp == (expansion or "site")
    out = tmp_path / "run"
    assert nlce_main(["--model", path, "--expansion", exp, "--max_order", "2", "--temp_bins", "4",
                      "--base_dir", str(out)]) == 0
    import qed_nlce
    run = qed_nlce.load(out)
    (p,) = run.points
    clusters = json.loads(run.clusters[p["cluster_set"]]["files"]["clusters.json"])
    info = json.loads(p["attrs"]["run_info"])
    assert len(clusters) == th["cost"]["clusters"]
    assert max(c["n_sites"] for c in clusters) == th["cost"]["largest_cluster_sites"]
    assert info["model"]["model_hash_default_cluster"] == ans["model_hash"]
    assert all(len(v) == 4 for v in p["specific_heat"]["partial"])
