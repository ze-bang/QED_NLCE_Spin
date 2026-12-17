"""The fit drivers either pass a fitted or chosen setting into the qed-nlce command line, or refuse it.

A fit that varies a parameter the NLCE runs never see reports a value with no effect on its curves, and a method the
runs silently replace is not the method the fit claims. Here every parameter the pyrochlore bond fit varies in the
NLCE runs must change the command line, and the settings the runs would not apply are refused: the bond fit's
random-transverse-field options (the field never reached the runs) and an ED method other than FULL in either fit
driver (qed-nlce diagonalizes every cluster in full whatever ``--method`` says).

No NLCE is run: ``subprocess.run`` is replaced by a recorder that stops the fit at its first qed-nlce call.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")

from qed_nlce.analysis import nlc_fit_bond, nlc_fit_triangular  # noqa: E402


class _Stop(BaseException):
    """Raised at the first qed-nlce call (a BaseException, so the fits' ``except Exception`` cannot swallow it)."""


_REAL_RUN = subprocess.run


def _is_nlce(cmd):
    return any("nlce" in str(c) for c in list(cmd)[:3])


def _no_run(cmd, *args, **kwargs):
    if not _is_nlce(cmd):  # anything else a library may start (none expected) runs as usual
        return _REAL_RUN(cmd, *args, **kwargs)
    raise _Stop


def _data_file(tmp_path):
    T = np.linspace(1.5, 15.0, 12)
    path = tmp_path / "c.dat"
    np.savetxt(path, np.column_stack([T, 1.0 / (1.0 + (T - 5.0) ** 2)]))
    return path


def _first_call(module, argv, tmp_path, monkeypatch, capsys):
    """Run ``module.main()`` with ``argv``: ('refused', stderr) on a usage error, else ('ran', first command line)."""
    calls = []

    def record(cmd, *args, **kwargs):
        if not _is_nlce(cmd):
            return _REAL_RUN(cmd, *args, **kwargs)
        calls.append([str(c) for c in cmd])
        raise _Stop

    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(module.subprocess, "run", record)
    monkeypatch.setattr(sys, "argv", [module.__name__, "--output_dir", str(tmp_path / "out"),
                                      "--work_dir", str(tmp_path / "work"), *argv])
    try:
        module.main()
    except SystemExit as e:
        assert e.code == 2, f"exit {e.code}, not a usage error"
        return "refused", capsys.readouterr().err
    except _Stop:
        return "ran", calls[0]
    raise AssertionError("the fit neither ran qed-nlce nor stopped with a usage error")


def _bond(tmp_path, extra, monkeypatch, capsys):
    argv = ["--exp_data", str(_data_file(tmp_path)), "--plot_only", "--max_order", "2", *extra]
    return _first_call(nlc_fit_bond, argv, tmp_path, monkeypatch, capsys)


@pytest.mark.parametrize("option,values,extra", [
    ("--initial_Jxx", ("0.1", "0.3"), []),
    ("--initial_Jyy", ("0.1", "0.3"), []),
    ("--initial_Jzz", ("1.0", "1.5"), []),
    ("--initial_g_renorm", ("0.9", "1.1"), ["--fit_g_renorm", "--h", "1.0"]),
])
def test_bond_fit_parameters_reach_the_command_line(option, values, extra, tmp_path, monkeypatch, capsys):
    cmds = []
    for v in values:
        kind, cmd = _bond(tmp_path, [*extra, option, v], monkeypatch, capsys)
        assert kind == "ran"
        cmds.append(cmd)
    assert cmds[0] != cmds[1], f"{option} {values} gave the same qed-nlce command line"


def test_bond_fit_random_field_reaches_the_runs_or_is_refused(tmp_path, monkeypatch, capsys):
    outs = [_bond(tmp_path, ["--fit_random_transverse_field", "--initial_random_transverse_field", w,
                             "--random_field_n_runs", "1"], monkeypatch, capsys) for w in ("0.1", "0.5")]
    if all(kind == "refused" for kind, _ in outs):
        assert all("random transverse field" in err for _, err in outs)
    else:
        assert outs[0] != outs[1], "two random-field values gave the same qed-nlce command line"


@pytest.mark.parametrize("option", ["fit_random_transverse_field", "initial_random_transverse_field",
                                    "random_transverse_field_bound_min", "random_transverse_field_bound_max",
                                    "random_field_n_runs", "disorder_seed_base", "num_workers"])
def test_bond_fit_refuses_each_random_field_option(option, tmp_path, monkeypatch, capsys):
    value = [] if option == "fit_random_transverse_field" else ["1"]
    kind, out = _bond(tmp_path, [f"--{option}", *value], monkeypatch, capsys)
    assert kind == "refused" and option in out, f"--{option} was accepted: {out}"


@pytest.mark.parametrize("global_params", [{"fit_random_transverse_field": True}, {"ED_method": "mTPQ"}])
def test_bond_fit_refuses_them_in_a_config(global_params, tmp_path, monkeypatch, capsys):
    config = tmp_path / "fit.json"
    config.write_text(json.dumps({"experimental_data": [{"file": str(_data_file(tmp_path)), "h": 0.0}],
                                  "global_params": global_params}))
    argv = ["--exp_config", str(config), "--plot_only", "--max_order", "2"]
    kind, out = _first_call(nlc_fit_bond, argv, tmp_path, monkeypatch, capsys)
    assert kind == "refused" and "refused" in out, f"{global_params} was accepted: {out}"


@pytest.mark.parametrize("method", ["mTPQ", "OSS"])
def test_bond_fit_refuses_an_ed_method_but_full(method, tmp_path, monkeypatch, capsys):
    kind, out = _bond(tmp_path, ["--ED_method", method], monkeypatch, capsys)
    assert kind == "refused" and "ED_method" in out, f"--ED_method {method} was accepted: {out}"


@pytest.mark.parametrize("method", ["mTPQ", "FULL_GPU"])
def test_triangular_fit_refuses_an_ed_method_but_full(method, tmp_path, monkeypatch, capsys):
    argv = ["--exp_data", str(_data_file(tmp_path)), "--max_order", "2", "--n_starts", "1", "--ed_method", method]
    kind, out = _first_call(nlc_fit_triangular, argv, tmp_path, monkeypatch, capsys)
    assert kind == "refused" and "ed_method" in out, f"--ed_method {method} was accepted: {out}"


def test_direct_callers_get_the_refusal(tmp_path, monkeypatch):
    """Scripts that import a fit driver and build fixed_params themselves bypass its parser."""
    monkeypatch.setattr(nlc_fit_bond.subprocess, "run", _no_run)
    monkeypatch.setattr(nlc_fit_triangular.subprocess, "run", _no_run)
    T = np.linspace(1.5, 15.0, 12)
    bond = {"max_order": 2, "h": 0.0, "field_dir": [1, 1, 1], "temp_bins": 10, "temp_min": 1.0, "temp_max": 20.0,
            "ED_path": "unused"}
    for bad in ({"ED_method": "mTPQ"}, {"fit_random_transverse_field": True}):
        with pytest.raises(ValueError, match="refused"):
            nlc_fit_bond.run_nlce([0.1, 0.1, 1.0, 0.3], {**bond, **bad}, T, str(tmp_path))
    tri = {"max_order": 2, "h": 0.0, "field_dir": [0, 0, 1], "temp_bins": 10, "temp_min": 1.0, "temp_max": 20.0,
           "model": "xxz_j1j2", "ED_path": "unused", "ed_method": "FULL_GPU"}
    with pytest.raises(ValueError, match="refused"):
        nlc_fit_triangular.run_nlce_triangular([1.0, 0.0], tri, T, str(tmp_path))
