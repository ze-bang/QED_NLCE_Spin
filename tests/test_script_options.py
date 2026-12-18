"""Every script answers ``--help`` and refuses options it does not know.

``qed_nlce/prep/check_system_feasibility.py`` read its options from ``sys.argv`` by hand: ``--help`` raised
``ValueError`` (the first argument was read as the site count) and a misspelt option (``--fixed_sz``) was dropped
without a word. The checks here cover the whole kind:

* every script in ``qed_nlce/`` and ``scripts/`` (every file with a ``__main__`` block, found anew on each run, so a
  new script is covered too) prints its usage for ``--help`` and exits 0;
* no file reads ``sys.argv`` by hand (indexing it, testing membership in it or counting it); argparse's
  ``parse_args`` answers ``--help`` and refuses unknown options by name;
* the feasibility script itself: unknown options, unknown methods and options that other options make ineffective
  are usage errors (exit 2), and its estimates equal the closed forms (2^N or C(N, n_up) states, 16 bytes each,
  times the vectors each method holds).
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("qed_nlce", "scripts")
FEASIBILITY = REPO_DIR / "qed_nlce" / "prep" / "check_system_feasibility.py"

_MAIN_BLOCK = re.compile(r"""^if __name__ == ["']__main__["']\s*:""", re.M)
_RELATIVE_IMPORT = re.compile(r"^from \.", re.M)   # module level only
# sys.argv[1] or sys.argv[2:] (index 0, the program name, and the slice [1:] handed to a parser are fine),
# "x in sys.argv", len(sys.argv), sys.argv.index/pop/remove
_HAND_PARSED_ARGV = re.compile(
    r"sys\.argv\[([1-9]\d*\]|[2-9]\d*:)|\bin sys\.argv\b|len\(sys\.argv\)|sys\.argv\.(index|pop|remove)\(")


def _python_files():
    for d in SOURCE_DIRS:
        yield from sorted(p for p in (REPO_DIR / d).rglob("*.py") if "__pycache__" not in p.parts)


def _scripts():
    return [p for p in _python_files() if _MAIN_BLOCK.search(p.read_text())]


def _command(path: Path) -> list[str]:
    """How the script is started: by path, as the fit drivers and geometries do, unless it has a module-level
    relative import (then as a module, ``python -m qed_nlce.<...>``, the way the package documents it)."""
    rel = path.relative_to(REPO_DIR)
    if rel.parts[0] == "qed_nlce" and _RELATIVE_IMPORT.search(path.read_text()):
        module = ".".join(rel.with_suffix("").parts)
        return [sys.executable, "-m", module.removesuffix(".__main__")]
    return [sys.executable, str(path)]


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_DIR), env.get("PYTHONPATH", "")) if p)
    env["MPLBACKEND"] = "Agg"
    return env


def _run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True, timeout=300)


def test_scripts_are_found():
    names = {p.relative_to(REPO_DIR).as_posix() for p in _scripts()}
    # one of each place a script lives, so a broken search can't pass by finding nothing
    for expected in ("qed_nlce/cli.py", "qed_nlce/__main__.py", "qed_nlce/prep/check_system_feasibility.py",
                     "qed_nlce/prep/generate_pyrochlore_clusters.py", "qed_nlce/analysis/nlc_fit_bond.py",
                     "qed_nlce/run/nlce.py", "scripts/benchmark_symmetry.py",
                     "scripts/audit_2026_11/oftlm_vs_exact.py"):
        assert expected in names, f"{expected} has a __main__ block but the script search missed it"


@pytest.mark.parametrize("script", _scripts(), ids=lambda p: p.relative_to(REPO_DIR).as_posix())
def test_every_script_answers_help(script, tmp_path):
    r = _run(_command(script) + ["--help"], cwd=tmp_path)
    assert r.returncode == 0 and "usage:" in r.stdout, (
        f"{script.relative_to(REPO_DIR)} --help: exit {r.returncode}, expected 0 with a usage text. Read the "
        f"options with argparse (parse_args prints the usage for --help).\nstdout: {r.stdout[-1500:]}\n"
        f"stderr: {r.stderr[-1500:]}")
    assert not any(tmp_path.iterdir()), f"--help wrote files: {sorted(p.name for p in tmp_path.iterdir())}"


def test_no_file_reads_argv_by_hand():
    found = []
    for path in _python_files():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if _HAND_PARSED_ARGV.search(line):
                found.append(f"{path.relative_to(REPO_DIR)}:{n}: {line.strip()}")
    assert not found, (
        "options read from sys.argv by hand miss --help and drop unknown options silently; read them with "
        "argparse.ArgumentParser.parse_args instead:\n" + "\n".join(found))


# ---------------------------------------------------------------------------- check_system_feasibility.py

def _feasibility():
    """The script as a stand-alone module (it is run by path; it needs nothing from the package)."""
    spec = importlib.util.spec_from_file_location("check_system_feasibility", FEASIBILITY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_feasibility_help_describes_the_router(tmp_path):
    r = _run([sys.executable, str(FEASIBILITY), "--help"], cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("usage: check_system_feasibility.py")
    for word in ("--fixed-sz", "--n-up", "--symmetries", "--symmetry-factor", "--method", "--krylov-dim",
                 "--exact_max_block", "--exact_max_sector", "--oftlm_fallback", "Exit status"):
        assert word in r.stdout, word


@pytest.mark.parametrize("argv, named", [
    (["32", "--fixed_sz"], "unrecognized arguments: --fixed_sz"),
    (["32", "--fixed-sz", "--n_up=3"], "unrecognized arguments: --n_up=3"),
    (["32", "--no-such-option"], "unrecognized arguments: --no-such-option"),
    (["32", "12"], "unrecognized arguments: 12"),
])
def test_feasibility_refuses_unknown_options_by_name(argv, named, tmp_path):
    r = _run([sys.executable, str(FEASIBILITY)] + argv, cwd=tmp_path)
    assert r.returncode == 2 and named in r.stderr, (r.returncode, r.stderr)
    assert "ED SYSTEM FEASIBILITY ANALYSIS" not in r.stdout


@pytest.mark.parametrize("argv, message", [
    ([], "the following arguments are required: num_sites"),
    (["--help-me"], "the following arguments are required: num_sites"),
    (["abc"], "invalid int value: 'abc'"),
    (["0"], "num_sites must be at least 1"),
    (["20", "--method=FOO"], "invalid choice: 'FOO'"),
    (["20", "--method=full"], "invalid choice: 'full'"),
    (["20", "--n-up=3"], "--n-up needs --fixed-sz"),
    (["20", "--fixed-sz", "--n-up=21"], "--n-up must be between 0 and num_sites = 20"),
    (["20", "--fixed-sz", "--n-up=-1"], "--n-up must be between 0 and num_sites = 20"),
    (["20", "--symmetry-factor=4"], "--symmetry-factor needs --symmetries"),
    (["20", "--symmetries", "--symmetry-factor=0.5"], "--symmetry-factor must be at least 1"),
    (["20", "--symmetries", "--symmetry-factor=nan"], "--symmetry-factor must be at least 1"),
    (["20", "--krylov-dim=30"], "--krylov-dim only enters --method DAVIDSON"),
    (["20", "--method=DAVIDSON", "--krylov-dim=0"], "--krylov-dim must be at least 1"),
])
def test_feasibility_refuses_wrong_input(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        _feasibility().parse_args(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_feasibility_estimates_equal_closed_forms():
    csf = _feasibility()
    est = csf.estimate_memory_requirements
    amp = 16                                   # bytes per complex double
    d20 = 2 ** 20
    r = est(20)                                # LANCZOS: 5 vectors
    assert (r["hilbert_dim"], r["vector_size"], r["total_memory"]) == (d20, amp * d20, 5 * amp * d20)
    assert est(20, use_fixed_sz=True)["hilbert_dim"] == comb(20, 10) == 184756
    assert est(20, use_fixed_sz=True, n_up=3)["hilbert_dim"] == comb(20, 3) == 1140
    assert est(20, use_fixed_sz=True, n_up=0)["hilbert_dim"] == 1
    assert est(20, use_symmetries=True, symmetry_reduction=4.0)["hilbert_dim"] == d20 // 4
    assert est(12, method="FULL")["total_memory"] == (2 ** 12) ** 2 * amp
    vectors = {"LANCZOS": 5, "LANCZOS_SELECTIVE": 5, "LANCZOS_NO_ORTHO": 5, "FTLM": 10, "LTLM": 10,
               "FTLM_GPU_FIXED_SZ": 5, "LANCZOS_GPU_FIXED_SZ": 5, "mTPQ": 3, "cTPQ": 3, "mTPQ_GPU": 3,
               "OFTLM": 16 + 12, "DAVIDSON": 50}
    assert set(vectors) | {"FULL"} == set(csf.METHODS)
    for method, n in vectors.items():
        assert est(20, method=method)["total_memory"] == n * amp * d20, method
    assert est(20, method="DAVIDSON", krylov_dim=30)["total_memory"] == 30 * amp * d20
    for bad in ("FOO", "full", "Lanczos"):
        with pytest.raises(ValueError, match="unknown method"):
            est(20, method=bad)


def test_feasibility_option_forms_agree(capsys):
    """``--method FTLM`` (the form the old parser dropped) and ``--method=FTLM`` give the same estimate."""
    csf = _feasibility()
    lines = []
    for argv in (["20", "--method", "FTLM"], ["20", "--method=FTLM"],
                 ["20", "--fixed-sz", "--n-up", "3"], ["20", "--fixed-sz", "--n-up=3"]):
        with pytest.raises(SystemExit) as e:
            csf.main(argv)
        assert e.value.code in (0, 1)          # fits or not: depends on the machine
        out = capsys.readouterr().out
        lines.append([s.strip() for s in out.splitlines() if s.strip().startswith(("Dimension:", "Est. total"))])
    assert lines[0] == lines[1] == ["Dimension:          1,048,576", "Est. total memory:  160.00 MB"]
    assert lines[2] == lines[3] == ["Dimension:          1,140", "Est. total memory:  89.06 KB"]
