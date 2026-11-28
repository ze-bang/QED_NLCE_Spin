"""Are topologically isomorphic but differently coloured tetrahedron chains isospectral for the
non-Kramers model with Jpmpm != 0 in zero field?  Exact spectra of two 4-tet chains (13 sites)
through the production engine."""
import itertools
import numpy as np
from qed_nlce.hamiltonians.cluster import ClusterData
from qed_nlce.hamiltonians.pyrochlore import build_pyrochlore_operator
from qed_nlce.ed.oftlm import spinhalf_to_qed
from qed_nlce.ed.engine import resolve_cluster_symmetry, full_spectrum


def chain(colours):
    """Chain of tets; consecutive tets share a site of the given sublattice colour."""
    sub, bonds = [], []
    prev_shared = None
    for t in range(len(colours) + 1):
        tet = {}
        if prev_shared is not None:
            tet[prev_shared[1]] = prev_shared[0]
        for s in range(4):
            if s not in tet:
                tet[s] = len(sub); sub.append(s)
        bonds += list(itertools.combinations(sorted(tet.values()), 2))
        if t < len(colours):
            prev_shared = (tet[colours[t]], colours[t])
    cd = ClusterData(cluster_id=0, order=len(colours) + 1, multiplicity=1.0, n_sites=len(sub))
    cd.edges = bonds
    cd.sublattice = {i: s for i, s in enumerate(sub)}
    return cd


def spec(cd, Jxx, Jyy, Jzz, h=0.0):
    op = build_pyrochlore_operator(cd, Jxx=Jxx, Jyy=Jyy, Jzz=Jzz, h=h)
    q = spinhalf_to_qed(op)
    return full_spectrum(q, resolve_cluster_symmetry(q))


for cols_a, cols_b in [((0, 1, 0), (0, 1, 2)), ((1, 2, 1), (1, 2, 3)), ((0, 1, 0), (1, 2, 3))]:
    for Jxx, Jyy, Jzz in [(-0.4, -0.4, 1.0), (-0.2, -1.0, 1.0), (0.5, -0.5, 1.0)]:
        ea, eb = spec(chain(cols_a), Jxx, Jyy, Jzz), spec(chain(cols_b), Jxx, Jyy, Jzz)
        print(cols_a, cols_b, "Jpm=%.2f Jpmpm=%.2f" % (-(Jxx + Jyy) / 4, (Jxx - Jyy) / 4),
              "max|dE| = %.3e" % float(np.max(np.abs(ea - eb))), flush=True)
