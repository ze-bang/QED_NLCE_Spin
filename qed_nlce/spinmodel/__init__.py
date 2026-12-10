"""NLCE of any spin-1/2 lattice model given as a ``spin_model/1`` lattice-form file.

``qed-nlce --model FILE --expansion site|bond|<types> --max_order N``. The file's reference reader, the
``spin_model`` package, must be importable. See :mod:`qed_nlce.spinmodel.run` for the summation and the output,
:mod:`.lattice` for what each expansion means and what it refuses, :mod:`.clusters` for the enumeration,
:mod:`.support` for the ``support/1`` answer (``qed-nlce --model FILE --support``).
"""
from .clusters import Cluster, ClusterSet, enumerate_clusters, hamiltonian_key
from .lattice import LatticeModel, RefusedModel
from .run import cluster_document, main, run
from .support import support

__all__ = ["LatticeModel", "RefusedModel", "Cluster", "ClusterSet", "enumerate_clusters", "hamiltonian_key",
           "run", "main", "cluster_document", "support"]
