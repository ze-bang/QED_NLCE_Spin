"""Pyrochlore tetrahedron clusters from the infinite-lattice enumeration
(qed_nlce.prep.pyrochlore_animals), and the exact high-temperature moments of the NLCE.

No ED: the 1/T^2 coefficient of C (the variance of H at infinite temperature) is computed exactly
from each cluster's operator in the Pauli basis, so the NLCE can be checked through order 7.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("pynauty")

from qed_nlce.ed.operator import OP_SM, OP_SP, OP_SZ  # noqa: E402
from qed_nlce.hamiltonians.cluster import ClusterData, read_cluster_file  # noqa: E402
from qed_nlce.hamiltonians.pyrochlore import (build_pyrochlore_operator,  # noqa: E402
                                              dedup_plan)
from qed_nlce.prep.pyrochlore_animals import (classify, site_position, tet_neighbours,  # noqa: E402
                                              tet_sites, write_cluster_set)

from test_cluster_correctness import PYROCHLORE_EXPECTED_COUNTS, PYROCHLORE_EXPECTED_MULTS  # noqa: E402


# --------------------------------------------------------------------------- enumeration


def test_topology_classes_match_frozen_reference_through_order_8():
    cs = classify(8, mode="topology", site_clusters=False)
    by = defaultdict(list)
    for c in cs.classes:
        by[c.order].append(round(float(c.multiplicity), 6))
    for o in range(1, 9):
        assert len(by[o]) == PYROCHLORE_EXPECTED_COUNTS[o], o
        assert sorted(by[o]) == PYROCHLORE_EXPECTED_MULTS[o], o


def test_colored_classes_match_legacy_periodic_generator():
    import qed_nlce.prep.generate_pyrochlore_clusters as G
    cs = classify(5, mode="colored", site_clusters=False)
    new = defaultdict(list)
    for c in cs.classes:
        new[c.order].append(round(float(c.multiplicity), 6))
    old_flag = G._COLOR_SUBLATTICE
    G._COLOR_SUBLATTICE = True
    try:
        _, _, tets = G.create_pyrochlore_lattice(7)
        cl, mults, _ = G.generate_clusters(G.build_tetrahedron_graph(tets), 5)
    finally:
        G._COLOR_SUBLATTICE = old_flag
    old = defaultdict(list)
    for c, m in zip(cl, mults):
        old[len(c)].append(round(m, 6))
    for o in range(1, 6):
        assert sorted(new[o]) == sorted(old[o]), o


@pytest.mark.parametrize("perms", [None, "kagome", "all"])
def test_total_lattice_constant_per_order_is_dedup_independent(perms):
    """sum_c L(c) per order = number of fixed animals per site, whatever the deduplication."""
    pp = {None: None, "kagome": [(0,) + p for p in itertools.permutations((1, 2, 3))],
          "all": list(itertools.permutations(range(4)))}[perms]
    ref = classify(6, mode="topology", site_clusters=True)
    cs = classify(6, mode="colored", color_perms=pp, site_clusters=True)
    tot = lambda s: {o: sum(c.multiplicity for c in cl) for o, cl in s.by_order().items()}  # noqa: E731
    assert tot(cs) == tot(ref)
    assert tot(cs)[0] == 1 and tot(cs)[1] == Fraction(1, 2) and tot(cs)[2] == 1


def test_site_clusters_and_their_subcluster_counts():
    cs = classify(3, mode="colored", site_clusters=True)
    sites = [c for c in cs.classes if c.order == 0]
    assert sorted(c.rep[0][3] for c in sites) == [0, 1, 2, 3]
    assert all(c.multiplicity == Fraction(1, 4) for c in sites)
    idx = {id(c): i for i, c in enumerate(cs.classes)}
    for c in cs.classes:
        if c.order == 0:
            assert c.subclusters == {}
            continue
        n_site_sub = sum(y for j, y in c.subclusters.items() if cs.classes[j].order == 0)
        assert n_site_sub == len(c.sites()) == 3 * c.order + 1   # trees up to order 5
        n_tet_sub = sum(y for j, y in c.subclusters.items() if cs.classes[j].order == 1)
        assert n_tet_sub == (c.order if c.order > 1 else 0)     # proper subclusters only
    assert idx  # silence unused


def _coloured_graph(tets):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(len(tets)))
    pos = {t: i for i, t in enumerate(tets)}
    for i, t in enumerate(tets):
        for nb, b in tet_neighbours(t):
            if nb in pos and pos[nb] > i:
                g.add_edge(i, pos[nb], c=b)
    return g


def test_ycs_against_independent_subgraph_count():
    """Y_cs = (#induced coloured embeddings of s in c) / |Aut(s)|, by networkx VF2."""
    import networkx as nx
    from networkx.algorithms import isomorphism as iso
    em = iso.categorical_edge_match("c", None)
    cs = classify(5, mode="colored", site_clusters=False)
    graphs = [_coloured_graph(c.rep) for c in cs.classes]
    auts = [sum(1 for _ in iso.GraphMatcher(g, g, edge_match=em).isomorphisms_iter()) for g in graphs]
    for i, c in enumerate(cs.classes):
        for j, s in enumerate(cs.classes):
            if s.order >= c.order:
                continue
            gm = iso.GraphMatcher(graphs[i], graphs[j], edge_match=em)
            n = sum(1 for _ in gm.subgraph_isomorphisms_iter())
            assert n % auts[j] == 0
            assert c.subclusters.get(j, 0) == n // auts[j], (i, j)
    assert nx  # silence unused


def test_written_cluster_files_roundtrip(tmp_path):
    cs = classify(5, mode="colored", site_clusters=True)
    write_cluster_set(cs, str(tmp_path))
    for c in cs.classes:
        cd = read_cluster_file(str(tmp_path / f"cluster_{c.cid}_order_{c.order}.dat"))
        assert cd.n_sites == len(c.sites())
        assert cd.multiplicity == pytest.approx(float(c.multiplicity))
        assert len(cd.tetrahedra) == c.order
        assert len(cd.edges) == 6 * c.order
        assert sorted(cd.sublattice.values()) == sorted(s[3] for s in c.sites())
    text = (tmp_path / "subclusters_info.txt").read_text()
    assert "Order 0" in text


# --------------------------------------------------------------------------- dedup plans


def _params(Jxx=-0.4, Jyy=-0.4, Jzz=1.0, h=0.0, field_dir=(1, 1, 1), **kw):
    d = dict(Jxx=Jxx, Jyy=Jyy, Jzz=Jzz, h=h, field_dir=field_dir)
    d.update(kw)
    return d


def test_dedup_plan_xxz_zero_field_is_topological():
    assert dedup_plan(_params()) == ("topology", [])


def test_dedup_plan_jpmpm_needs_colours_even_in_zero_field():
    mode, perms = dedup_plan(_params(Jxx=-0.2, Jyy=-1.0))
    assert mode == "colored"
    assert len(perms) == 24          # the full T_d action on sublattices (with V = phase or K)


def test_dedup_plan_111_field():
    mode, perms = dedup_plan(_params(Jxx=-0.2, Jyy=-1.0, h=0.7))
    assert mode == "colored"
    assert sorted(perms) == sorted((0,) + p for p in itertools.permutations((1, 2, 3)))
    # Q is C3 and mirror(+K) invariant: the same six permutations survive
    assert sorted(dedup_plan(_params(Jxx=-0.2, Jyy=-1.0, h=0.7), ["Q", "magnetization"])[1]) == sorted(perms)
    # sublattice-dependent couplings still allow the kagome permutations
    assert len(dedup_plan(_params(Jxx=-0.2, Jyy=-1.0, h=0.7, dJ={"zz_apex": 0.1}))[1]) == 6


def test_dedup_plan_100_field():
    mode, perms = dedup_plan(_params(Jxx=-0.2, Jyy=-1.0, h=0.7, field_dir=(1, 0, 0)))
    assert mode == "colored"
    # n.z_b = (+, +, -, -)/sqrt3: only permutations within {0, 1} and {2, 3}
    assert set(perms) <= {(0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2)}
    assert (0, 1, 2, 3) in perms


def test_dedup_plan_magnetization_observable_in_zero_field_needs_colours():
    assert dedup_plan(_params(), ["magnetization"])[0] == "colored"
    assert dedup_plan(_params(), ["zz_apex"])[0] == "colored"


# --------------------------------------------------------------------------- high-T moments

_PAULI = {OP_SZ: {"Z": 0.5}, OP_SP: {"X": 0.5, "Y": 0.5j}, OP_SM: {"X": 0.5, "Y": -0.5j}}


def _variance(op) -> float:
    """Tr(H^2)/D - (Tr H/D)^2, exactly, from the Pauli expansion of the terms."""
    coef = defaultdict(complex)
    for o, s, c in op.single:
        for p, a in _PAULI[o].items():
            coef[((s, p),)] += c * a
    for o1, s1, o2, s2, c in op.two:
        assert s1 != s2
        for p1, a1 in _PAULI[o1].items():
            for p2, a2 in _PAULI[o2].items():
                coef[tuple(sorted(((s1, p1), (s2, p2))))] += c * a1 * a2
    for v in coef.values():
        assert abs(v.imag) < 1e-12
    return float(sum(v.real ** 2 for v in coef.values()))


def _cluster_data(c, induced: bool = False) -> ClusterData:
    sites = c.sites()
    idx = {s: i for i, s in enumerate(sites)}
    cd = ClusterData(cluster_id=c.cid, order=c.order, multiplicity=float(c.multiplicity),
                     n_sites=len(sites))
    cd.sublattice = {i: s[3] for s, i in idx.items()}
    if c.order:
        cd.tetrahedra = [tuple(idx[s] for s in tet_sites(t)) for t in c.rep]
        cd.edges = [e for tv in cd.tetrahedra for e in itertools.combinations(tv, 2)]
    if induced:   # the pre-audit bond set: every pair of cluster sites at nearest-neighbour distance
        P = np.array([site_position(s) for s in sites])
        d = np.linalg.norm(P[:, None] - P[None], axis=-1)
        cd.edges = [(i, j) for i in range(len(sites)) for j in range(i + 1, len(sites))
                    if abs(d[i, j] - np.sqrt(2) / 4) < 1e-9]
        cd.tetrahedra = []
    return cd


def _nlce_variance(cs, params, induced=False):
    W = {}
    by_order = defaultdict(float)
    for i, c in enumerate(cs.classes):          # classes are ordered by order
        P = _variance(build_pyrochlore_operator(_cluster_data(c, induced), **params))
        W[i] = P - sum(y * W[j] for j, y in c.subclusters.items())
        by_order[c.order] += float(c.multiplicity) * W[i]
    return np.cumsum([by_order[o] for o in sorted(by_order)])


def _series_ct2(Jxx, Jyy, Jzz, h, **_):
    Jpm, Jpmpm = -(Jxx + Jyy) / 4, (Jxx - Jyy) / 4
    return (h * h / 3 + 12 * (Jzz ** 2 / 16 + Jpm ** 2 / 2 + Jpmpm ** 2 / 2)) / 4


@pytest.mark.parametrize("p", [
    dict(Jxx=0.0, Jyy=0.0, Jzz=0.0, h=1.0),                 # field only: h^2/12
    dict(Jxx=-0.4, Jyy=-1.0, Jzz=1.3, h=0.8),               # full non-Kramers model in [111] field
    dict(Jxx=-0.4, Jyy=-0.4, Jzz=1.0, h=0.0),               # XXZ, zero field
])
def test_high_T_ct2_exact_at_every_order_through_7(p):
    mode, perms = dedup_plan(_params(**p))
    cs = classify(7, mode=mode, color_perms=perms, site_clusters=True)
    S = _nlce_variance(cs, _params(**p))
    exact = _series_ct2(**p)
    assert S[0] == pytest.approx(p["h"] ** 2 / 12, abs=1e-12)     # order 0: single sites
    np.testing.assert_allclose(S[1:], exact, rtol=1e-10, atol=1e-12)


def test_induced_bond_set_breaks_the_high_T_series_from_order_5():
    """Regression for the pre-audit cluster Hamiltonian (all NN pairs of cluster sites)."""
    p = dict(Jxx=-0.4, Jyy=-0.4, Jzz=1.0, h=0.0)
    cs = classify(6, mode="colored", site_clusters=True)
    good = _nlce_variance(cs, _params(**p))
    bad = _nlce_variance(cs, _params(**p), induced=True)
    np.testing.assert_allclose(good[1:], _series_ct2(**p), rtol=1e-10)
    np.testing.assert_allclose(bad[1:5], good[1:5], rtol=1e-10)     # orders 1-4 unaffected
    assert abs(bad[5] - good[5]) > 1e-3                               # order 5: the ring bonds
