"""Phase conventions of the non-Kramers pyrochlore model.

* The NLCE builder must equal QED_Spin's built-in ``HamiltonianBuilder.pyrochlore_non_kramers``
  term by term (Jpmpm * g_ab on S^- S^-, its conjugate on S^+ S^+).
* The quadrupole Q must be invariant under the C3 rotation about [111] that leaves H invariant
  (sublattices 1 -> 2 -> 3 with the global pseudospin rotation S^+ -> e^{2 pi i/3} S^+), and the
  Zeeman term must be the [111] magnetization.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from qed_nlce.ed.operator import OP_SM, OP_SP, OP_SZ
from qed_nlce.hamiltonians.cluster import ClusterData
from qed_nlce.hamiltonians.pyrochlore import (build_pyrochlore_observables,
                                              build_pyrochlore_operator)

J = dict(Jxx=-0.37, Jyy=-1.11, Jzz=1.43)


def _tet(sub=(0, 1, 2, 3)) -> ClusterData:
    cd = ClusterData(cluster_id=0, order=1, multiplicity=1.0, n_sites=4)
    cd.sublattice = {i: s for i, s in enumerate(sub)}
    cd.tetrahedra = [(0, 1, 2, 3)]
    cd.edges = list(itertools.combinations(range(4), 2))
    return cd


def _dense(op, n):
    sz = np.diag([0.5, -0.5]).astype(complex)
    sp = np.array([[0, 1], [0, 0]], dtype=complex)
    sm = sp.T.copy()
    loc = {OP_SZ: sz, OP_SP: sp, OP_SM: sm}

    def site(o, i):
        m = np.array([[1.0 + 0j]])
        for k in range(n):
            m = np.kron(m, loc[o] if k == i else np.eye(2))
        return m

    H = np.zeros((2 ** n, 2 ** n), complex)
    for o, s, c in op.single:
        H += c * site(o, s)
    for o1, s1, o2, s2, c in op.two:
        H += c * site(o1, s1) @ site(o2, s2)
    return H


def _c3_unitary(n_sites_sub, theta):
    """Site permutation 1->2->3 (sublattice 0 fixed) on a single tetrahedron, then
    exp(i theta S^z_tot)."""
    perm = {0: 0, 1: 2, 2: 3, 3: 1}            # site i (sublattice i) -> site perm[i]
    n = 4
    D = 2 ** n
    P = np.zeros((D, D))
    for s in range(D):
        bits = [(s >> (n - 1 - k)) & 1 for k in range(n)]   # kron order: site 0 is the MSB
        new = [0] * n
        for i in range(n):
            new[perm[i]] = bits[i]
        t = sum(b << (n - 1 - k) for k, b in enumerate(new))
        P[t, s] = 1
    szt = np.zeros(D)
    for s in range(D):
        szt[s] = sum(0.5 if (s >> (n - 1 - k)) & 1 == 0 else -0.5 for k in range(n))
    # basis bit 0 = up in the kron order above (diag(+1/2, -1/2))
    return np.diag(np.exp(1j * theta * szt)) @ P


def _symmetries_of_H(H):
    return [th for th in np.linspace(0, 2 * np.pi, 12, endpoint=False)
            if np.allclose(_c3_unitary(4, th) @ H @ _c3_unitary(4, th).conj().T, H, atol=1e-12)]


def test_hamiltonian_is_c3_invariant_and_q_is_too():
    """The physical C3 (U^3 = 1, theta = 2 pi/3) leaves H and Q invariant. The other solution,
    theta = -pi/3, is C3 times the pi rotation exp(i pi S^z_tot) -- itself a symmetry of H under
    which Q -> -Q (so <Q> = 0 unless hQ != 0)."""
    H = _dense(build_pyrochlore_operator(_tet(), **J, h=0.6), 4)
    Q = _dense(build_pyrochlore_observables(_tet(), ["Q"])["Q"], 4)
    found = _symmetries_of_H(H)
    assert np.allclose(sorted(found), [2 * np.pi / 3, 5 * np.pi / 3])
    U = _c3_unitary(4, 2 * np.pi / 3)
    assert np.allclose(np.linalg.matrix_power(U, 3), np.eye(16))
    assert np.allclose(U @ Q @ U.conj().T, Q, atol=1e-12)
    U2 = _c3_unitary(4, 5 * np.pi / 3)
    assert np.allclose(U2 @ Q @ U2.conj().T, -Q, atol=1e-12)


def test_old_q_weights_were_not_c3_invariant():
    """(2Sx1 - Sx2 - Sx3)/sqrt3 + (Sy2 - Sy3) -- the Classical_MCMC_Spin expression -- is not
    invariant (not even up to sign) under the C3 symmetry of THIS (QED_Spin) phase convention."""
    H = _dense(build_pyrochlore_operator(_tet(), **J, h=0.6), 4)
    Q_new = _dense(build_pyrochlore_observables(_tet(), ["Q"])["Q"], 4)
    # Q_old = Q_new + 2 (Sy2 - Sy3)
    from qed_nlce.ed.operator import SpinHalfOperator
    op = SpinHalfOperator(4)
    for site, sign in ((2, 1.0), (3, -1.0)):
        op.add_single(OP_SP, site, sign * 2 * (-0.5j))      # 2 * sign * S^y = sign*(-i)(S+ - S-)
        op.add_single(OP_SM, site, sign * 2 * (0.5j))
    Q_old = Q_new + _dense(op, 4)
    for theta in _symmetries_of_H(H):
        U = _c3_unitary(4, theta)
        R = U @ Q_old @ U.conj().T
        assert not np.allclose(R, Q_old, atol=1e-8)
        assert not np.allclose(R, -Q_old, atol=1e-8)


def test_zeeman_is_minus_h_times_magnetization():
    for fd in ((1, 1, 1), (0, 0, 1), (1, 1, 0)):
        H1 = build_pyrochlore_operator(_tet(), **J, h=0.9, field_dir=fd)
        H0 = build_pyrochlore_operator(_tet(), **J, h=0.0, field_dir=fd)
        M = build_pyrochlore_observables(_tet(), ["magnetization"], field_dir=fd)["magnetization"]
        np.testing.assert_allclose(_dense(H1, 4) - _dense(H0, 4), -0.9 * _dense(M, 4), atol=1e-13)


def test_bond_class_operators_are_dH_dJ():
    names = ["zz_apex", "zz_kag", "pm_apex", "pm_kag", "pmpm_apex", "pmpm_kag"]
    O = build_pyrochlore_observables(_tet(), names)
    H0 = _dense(build_pyrochlore_operator(_tet(), **J), 4)
    for k in names:
        Hd = _dense(build_pyrochlore_operator(_tet(), **J, dJ={k: 1e-3}), 4)
        np.testing.assert_allclose((Hd - H0) / 1e-3, _dense(O[k], 4), atol=1e-9)


def test_matches_qed_builtin_non_kramers_builder():
    qed = pytest.importorskip("qed")
    from qed import input as qi
    from qed_nlce.ed.oftlm import spinhalf_to_qed
    # a 2-tetrahedron cluster sharing a site of sublattice 2 (7 sites)
    sub = [0, 1, 2, 3, 0, 1, 3]
    tets = [(0, 1, 2, 3), (4, 5, 2, 6)]
    cd = ClusterData(cluster_id=0, order=2, multiplicity=1.0, n_sites=7)
    cd.sublattice = dict(enumerate(sub))
    cd.tetrahedra = tets
    cd.edges = [e for t in tets for e in itertools.combinations(t, 2)]
    pos = [[0, 0, 0]] * 7
    bonds = sorted({tuple(sorted(e)) for e in cd.edges})
    lat = qi.lattice.from_neighbor_lists(pos, bonds, sublattice=sub)
    ref = qi.HamiltonianBuilder(7).pyrochlore_non_kramers(lat, J["Jxx"], J["Jyy"], J["Jzz"]).to_operator()
    ours = spinhalf_to_qed(build_pyrochlore_operator(cd, **J))

    def canon(op):
        d = {}
        for c, ops, sites in op.terms():
            key = tuple(sorted(zip(sites, ops)))
            d[key] = d.get(key, 0) + complex(c)
        return {k: v for k, v in d.items() if abs(v) > 1e-14}

    a, b = canon(ours), canon(ref)
    assert set(a) == set(b)
    for k in a:
        assert abs(a[k] - b[k]) < 1e-12, k
