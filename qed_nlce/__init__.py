"""NLCE (Numerical Linked Cluster Expansion) -- a standalone modern
NLCE package built on top of the ``qed`` Python package.

Public package layout
---------------------

* :mod:`qed_nlce.core`
    Abstractions: :class:`Geometry`, :class:`Pipeline`, registries,
    :class:`NLCEWorkflow` orchestrator, and the in-process ED bridge
    (:class:`EDOptions`, :func:`run_ed_in_process`, plus I/O helpers).
    Each cluster's ED step is dispatched through the canonical
    ``qed.eigs(H, ...)`` / ``qed.thermal(H, T, ...)`` Python verbs
    directly; there is no ``./ED`` subprocess path.

* :mod:`qed_nlce.geometries`
    Concrete lattice implementations: ``pyrochlore``,
    ``triangular_triangle``. Importing this
    subpackage triggers all geometry registrations.

* :mod:`qed_nlce.pipelines`
    Concrete ED-strategy implementations: ``full_ed``,
    ``lanczos_boost``, ``ftlm``. Importing this subpackage triggers
    all pipeline registrations.

* :mod:`qed_nlce.cli`
    Unified CLI: ``python -m qed_nlce``. Selects one geometry
    and one pipeline at the command line, composes them via
    :class:`NLCEWorkflow`, runs the four-step pipeline for every
    parameter point. A run writes exactly ``nlce.h5`` and ``nlce.log``.

* :mod:`qed_nlce.results`
    The ``nlce.h5`` format: :func:`load` (``qed_nlce.load(path)``) returns
    the arrays per point; :func:`load_point` reads one point.

* :mod:`qed_nlce.prep`
    Cluster generators (run by ``Geometry`` implementations).

* :mod:`qed_nlce.run`
    NLCE summation kernels (run by ``Pipeline`` implementations) plus
    the legacy per-lattice driver scripts (now thin shims over the
    unified CLI).

Quick API entry::

    from qed_nlce.core import (
        get_geometry, get_pipeline, NLCEWorkflow,
    )
    from qed_nlce import geometries, pipelines  # trigger registration
    geom = get_geometry("pyrochlore")
    pipe = get_pipeline("ftlm")
    # ... build args via argparse, then NLCEWorkflow(geom, pipe, args).run()

Backward compatibility
----------------------

The old :mod:`qed_nlce._common` module is preserved as a
re-export shim of the new modules in :mod:`qed_nlce.core`, so
external scripts importing ``from qed_nlce._common import ...``
continue to work.
"""

__version__ = "0.1.0"  # = pyproject.toml (tests/test_support.py checks)

# core: abstractions + workflow orchestrator + ED bridge
from . import core  # noqa: F401

# legacy shim — re-exports from .core (kept for downstream callers)
from . import _common  # noqa: F401

__all__ = ["core", "_common", "support", "load", "load_point", "__version__"]

from .results import load, load_point  # noqa: E402,F401  (the reader of nlce.h5)


def support(model, expansion=None, max_order=None) -> dict:
    """The ``support/1`` answer: can this code run the spin_model/1 file ``model`` (a path, JSON string or
    document), with which expansion and at what cost. See :mod:`qed_nlce.spinmodel.support`."""
    from .spinmodel.support import support as _support
    return _support(model, expansion=expansion, max_order=max_order)


def _autodiscover_extensions() -> None:
    """Trigger registration of all bundled geometries and pipelines.

    Called on import so that downstream consumers can do ``from
    qed_nlce.core import get_geometry`` without first having
    to import the geometry/pipeline subpackages explicitly.
    """
    from . import geometries  # noqa: F401  -- registration side-effect
    from . import pipelines  # noqa: F401  -- registration side-effect


_autodiscover_extensions()
