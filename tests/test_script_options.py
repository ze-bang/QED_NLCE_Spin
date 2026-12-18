"""Every script answers ``--help`` and refuses options it does not know.

A script (``check_system_feasibility.py``, removed in 1.1.0) read its options from ``sys.argv`` by hand: ``--help``
raised ``ValueError`` (the first argument was read as the site count) and a misspelt option (``--fixed_sz``) was
dropped without a word. The checks here cover the whole kind:

* every script in ``qed_nlce/`` and ``scripts/`` (every file with a ``__main__`` block, found anew on each run, so a
  new script is covered too) prints its usage for ``--help`` and exits 0;
* no file reads ``sys.argv`` by hand (indexing it, testing membership in it or counting it); argparse's
  ``parse_args`` answers ``--help`` and refuses unknown options by name.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("qed_nlce", "scripts")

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
    for expected in ("qed_nlce/cli.py", "qed_nlce/__main__.py", "qed_nlce/prep/generate_pyrochlore_clusters.py",
                     "qed_nlce/analysis/nlc_fit_bond.py", "qed_nlce/run/nlce.py", "scripts/benchmark_symmetry.py",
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
