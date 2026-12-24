"""``support/1``: can QED_NLCE_Spin run this model file, and at what cost?

    qed-nlce --model FILE --support [--expansion site|bond|<types>] [--max_order N]

    from qed_nlce import support
    answer = support("model.json", expansion=None, max_order=None)    # a path, a JSON string or a document

The answer is one JSON document of the shared ``support/1`` shape, for the six tasks ``ground_state``,
``spectrum``, ``thermodynamics``, ``dynamics``, ``quench`` and ``classical_order``::

    {"schema": "support/1", "code": "QED_NLCE_Spin", "version": "1.2.0", "commit": "<git commit>",
     "model_hash": "<spin_model hash of the file>", "spin_model_version": "1.0.0",
     "tasks": {"thermodynamics": {"can": true, "engine": "nlce:site",
                                  "cost": {"core_hours": null, "memory_gb": null, "max_order": 4,
                                           "clusters": 5, "largest_cluster_sites": 4},
                                  "reasons": [], "approximation": "..."},
               "ground_state": {"can": false, "engine": null, "cost": null,
                                "reasons": ["NLCE gives thermodynamics only"]}, ...}}

* Only ``thermodynamics`` can be true: the expansion gives the energy, heat capacity, entropy and free energy per
  site of the infinite lattice. Every other task is refused with the reason "NLCE gives thermodynamics only".
* ``thermodynamics`` is true exactly when ``qed-nlce --model FILE --expansion EXP --max_order N`` would run: the
  answer reads the file with the same functions as a run (:func:`.run.read_document`,
  :func:`.run.lattice_and_clusters`) and turns each refusal of a run into its reason, word for word (spin other
  than 1/2, the explicit form, a term the expansion cannot place, an expansion type the file lacks, a document
  the reference reader rejects), plus the run's own check that QED_Spin imports and has ``qed.from_spin_model``.
* ``engine`` is ``nlce:<expansion>``, the ``--expansion`` value a run would use. Without one the answer is for
  ``site``, which places every term of any spin-1/2 lattice-form file.
* ``cost`` (with ``max_order``): the two keys every support/1 cost carries, ``core_hours`` and ``memory_gb``,
  both null (there is no core-hour or memory estimate), then ``max_order``, ``clusters``, the number of distinct
  clusters a run diagonalizes completely (all orders, single sites included), and ``largest_cluster_sites``, the
  number of sites of the largest. ``cost`` is null without ``max_order``.
* ``approximation`` says what a "can" gives up: the series is truncated at a finite order.
"""
from __future__ import annotations

import logging
from .lattice import RefusedModel, import_spin_model
# by name: the package attribute ``run`` is the function run(), not the module
from .run import lattice_and_clusters, qed_unavailable, read_document, t3_commit

__all__ = ["support", "SCHEMA", "CODE", "TASKS", "DEFAULT_EXPANSION", "THERMODYNAMICS_ONLY", "APPROXIMATION"]

SCHEMA = "support/1"
CODE = "QED_NLCE_Spin"
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
DEFAULT_EXPANSION = "site"
THERMODYNAMICS_ONLY = "NLCE gives thermodynamics only"
APPROXIMATION = ("energy, heat capacity, entropy and free energy per site of the infinite lattice (no "
                 "susceptibility) from the linked-cluster series truncated at the chosen order; trustworthy at "
                 "temperatures where successive orders agree")


def _version() -> str:
    from .. import __version__
    return __version__


def _normalized(expansion: str) -> str:
    if expansion in ("site", "bond"):
        return expansion
    return ",".join(x.strip() for x in str(expansion).split(",") if x.strip()) or str(expansion)


def support(model, expansion: str | None = None, max_order: int | None = None) -> dict:
    """The ``support/1`` answer for ``model`` (a spin_model/1 file path, JSON string or document) with
    ``expansion`` (default ``site``) and, for the cost, ``max_order`` (module docstring). Raises ValueError only
    for a ``max_order`` below 1, which is a usage error, not an answer about the model."""
    if max_order is not None and int(max_order) < 1:
        raise ValueError("max_order must be at least 1")
    expansion = DEFAULT_EXPANSION if expansion is None else expansion
    try:
        sm = import_spin_model()
    except ImportError:
        sm = None

    reasons, cost, doc = [], None, None
    try:
        doc = read_document(model)
        _, cset = lattice_and_clusters(doc, expansion, None if max_order is None else int(max_order))
        if cset is not None:
            cost = {"core_hours": None, "memory_gb": None, "max_order": int(max_order),
                    "clusters": len(cset.clusters), "largest_cluster_sites": max(c.n_sites for c in cset.clusters)}
    except (RefusedModel, ImportError) as exc:
        reasons.append(str(exc))
    except Exception as exc:  # a run stops with the same exception
        reasons.append(f"reading the model failed with {type(exc).__name__}: {exc} (a run stops the same way)")
    why = qed_unavailable()
    if why:
        reasons.append(why)

    model_hash = None
    if sm is not None and isinstance(doc, dict):
        try:
            model_hash = sm.load(doc).hash
        except Exception as exc:
            logging.warning("no model_hash in the answer, spin_model cannot read the model: %s: %s", type(exc).__name__, exc)

    tasks = {}
    for task in TASKS:
        if task != "thermodynamics":
            tasks[task] = {"can": False, "engine": None, "cost": None, "reasons": [THERMODYNAMICS_ONLY]}
        elif reasons:
            tasks[task] = {"can": False, "engine": None, "cost": None, "reasons": reasons}
        else:
            tasks[task] = {"can": True, "engine": f"nlce:{_normalized(expansion)}", "cost": cost, "reasons": [],
                           "approximation": APPROXIMATION}
    return {"schema": SCHEMA, "code": CODE, "version": _version(), "commit": t3_commit(),
            "model_hash": model_hash,
            "spin_model_version": getattr(sm, "__version__", None) if sm is not None else None,
            "tasks": tasks}

