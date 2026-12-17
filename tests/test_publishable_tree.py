"""Every file in the repository could be published.

A diagnostics folder with batch logs, stack dumps and absolute paths on a shared cluster filesystem (and a
batch account) was once committed with the code. This test reads every text file of the tree and refuses such
site-specific text, so the next one fails here instead of being published.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from qed_nlce.analysis import nlc_fit_bond

REPO_DIR = Path(__file__).resolve().parents[1]
THIS_FILE = Path(__file__).resolve().relative_to(REPO_DIR)

# Absolute paths on shared cluster filesystems or in a user's home folder, and batch-account options.
SITE_TEXT = re.compile(
    r"(?<![\w.$}])/(?:project|scratch|lustre\d*|cvmfs|home/[a-z][a-z0-9_]*)/"
    r"|~/lin" r"ks/"
    r"|--account[= ]"
)
SKIP_DIRS = {"__pycache__", "build", "dist"}
MAX_BYTES = 1 << 20


def _text_files():
    for path in sorted(REPO_DIR.rglob("*")):
        rel = path.relative_to(REPO_DIR)
        if rel == THIS_FILE:
            continue
        if any(p in SKIP_DIRS or p.endswith(".egg-info") or (p.startswith(".") and p != ".github")
               for p in rel.parts[:-1]):
            continue
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        yield rel, data.decode("utf-8", errors="replace")


def test_no_cluster_paths_or_batch_accounts():
    hits = []
    for rel, text in _text_files():
        for lineno, line in enumerate(text.splitlines(), 1):
            m = SITE_TEXT.search(line)
            if m:
                hits.append(f"{rel}:{lineno}: {m.group(0)!r}")
    assert not hits, (
        "site-specific text in the repository (absolute cluster or home paths, batch accounts). "
        "Use relative paths, environment variables or placeholders such as <your_scratch_dir>, and keep the "
        "batch scripts and logs of one machine out of the repository:\n  " + "\n  ".join(hits)
    )


def _abs(*parts):
    return "/" + "/".join(parts)


def test_scan_sees_the_kind_it_refuses():
    bad = [f'  File "{_abs("lustre09", "proj" "ect", "1234", "user", "x.py")}", line 9',
           "#SBATCH --account=abc",
           f"cd {_abs('scr' 'atch', 'someone')}",
           "ROOT=~/lin" "ks/projects/x",
           _abs("ho" "me", "someone", "venv", "bin", "python")]
    good = ["--base_dir nlce_work", "$SLURM_TMPDIR/run", "#SBATCH --mem=128G", "${HOME}/x", "a/proj" "ect/b"]
    assert all(SITE_TEXT.search(s) for s in bad)
    assert not any(SITE_TEXT.search(s) for s in good)


def test_fit_bond_refuses_a_run_without_data(monkeypatch, capsys):
    """``nlc_fit_bond.py`` once defaulted ``--exp_data`` to one sample's file name; now the data must be given."""
    monkeypatch.setattr(sys, "argv", ["nlc_fit_bond.py"])
    with pytest.raises(SystemExit) as exc:
        nlc_fit_bond.main()
    assert exc.value.code == 2
    assert "--exp_data FILE" in capsys.readouterr().err
