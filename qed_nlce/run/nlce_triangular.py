#!/usr/bin/env python3
"""Legacy compatibility shim -- triangular lattice, full / ScaLAPACK ED.

Preserved for downstream analysis scripts (e.g.
``analysis/nlc_convergence_triangular*.py``, ``analysis/nlc_fit*.py``)
that invoke this file by path. For new work, use the unified CLI
directly::

    # triangle-based expansion (the historical default)
    python -m qed_nlce \\
        --geometry=triangular_triangle --pipeline=full_ed --max_order=4 ...


The translation layer below maps the legacy flag set onto the
unified CLI's flags.

NLCE on the triangular lattice runs ONLY through the triangle-based
expansion (``triangular_triangle``, order = number of triangles: order 2
is two triangles, and so on), which is normalized PER SITE. The legacy
``--site_based`` flag is retired -- the site-based expansion converges
poorly on a frustrated lattice and now exists only as a correctness
oracle (see ``tests/oracle/site_generator.py``).
"""

from __future__ import annotations

import os
import sys
import time

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qed_nlce.cli import main as unified_main  # noqa: E402


def _translate_argv(argv: list[str]) -> list[str]:
    """Map legacy nlce_triangular.py argv onto the unified CLI argv.

    Adds ``--geometry=triangular_triangle --pipeline=full_ed`` and forwards
    every other option unchanged, ``--method`` included: ``qed-nlce`` accepts
    the values earlier runs used (``FULL``, ``FULL_SYMMETRIZED``) and refuses
    any other with an error naming them.
    """
    # Triangle-based expansion is the ONLY NLCE path on the triangular lattice
    # (per-site normalized). --site_based is retired; fail loudly rather than
    # silently running a different expansion.
    if "--site_based" in argv:
        raise SystemExit(
            "--site_based is retired: NLCE on the triangular lattice runs only "
            "through the triangle-based expansion (order = #triangles), which "
            "is per-site normalized. The site-based expansion is DELETED; its "
            "generator survives only as a test oracle "
            "(tests/oracle/site_generator.py)."
        )
    return ["--geometry=triangular_triangle", "--pipeline=full_ed", *argv]


def main() -> int:
    argv = _translate_argv(sys.argv[1:])
    return unified_main(argv)


if __name__ == "__main__":
    start = time.time()
    rc = main()
    print(f"\nTotal execution time: {(time.time() - start) / 60:.2f} minutes")
    sys.exit(rc)
