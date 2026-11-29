"""Build the pyrochlore spin-1/2 Hamiltonian (and observables) for one NLCE cluster.

Model (local [111] frames, spin-1/2, op codes 0=S^+, 1=S^-, 2=S^z)::

    Jpm   = -(Jxx + Jyy) / 4
    Jpmpm =  (Jxx - Jyy) / 4
    gamma = exp(i 2 pi / 3)
    g_ab  = _NON_KRAMERS[a, b]      (a, b = sublattices of the two sites)

    H = sum_{<ij>} [ Jzz S^z_i S^z_j
                     - Jpm (S^+_i S^-_j + S^-_i S^+_j)
                     + Jpmpm (g_ab S^-_i S^-_j + conj(g_ab) S^+_i S^+_j) ]
        - h sum_i (n . z_i) S^z_i                     (n = unit field direction)
        - hQ Q
        - sum_i Delta_i (cos phi_i S^x_i + sin phi_i S^y_i)   (optional, ``h_transverse``)

The last term is the random transverse field (non-Kramers strain splitting) when its
``t_i = Delta_i exp(i phi_i)`` are drawn per realization (:mod:`qed_nlce.ed.disorder`); the
cluster files hold the Hamiltonian without it and the ED step adds each realization.

Phase convention
----------------
``Jpmpm g_ab`` multiplies ``S^- S^-`` and its conjugate ``S^+ S^+``. This is exactly QED_Spin's
built-in ``HamiltonianBuilder.pyrochlore_non_kramers`` (``tests/test_pyrochlore_conventions.py``
compares the two term by term). Classical_MCMC_Spin's non-Kramers unit cell puts
``exp(i theta_ab) = g_ab`` on ``S^+ S^+`` instead: its Hamiltonian is the complex conjugate of this
one in the S^z basis, i.e. the same model with ``S^y -> -S^y`` (equivalently, with sublattices 2 and
3 exchanged). Spectra and every S^z observable (magnetization, Jzz bond energies) agree between
the two; S^x / S^y observables need ``S^y_NLCE = -S^y_MC``.

Quadrupole Q
------------
``Q = (2 S^x_1 - S^x_2 - S^x_3) / sqrt(3) - (S^y_2 - S^y_3)`` in THIS convention: the combination of
the kagome-site quadrupoles that is invariant under the C3 rotation about [111] (sublattices
1 -> 2 -> 3 combined with the global pseudospin rotation S^+ -> exp(2 pi i / 3) S^+ under which H
is invariant). It is the MC-convention expression ``(2 S^x_1 - S^x_2 - S^x_3)/sqrt3 + (S^y_2 - S^y_3)``
rewritten with ``S^y_MC = -S^y_NLCE``. (An earlier version used the MC expression verbatim with the
NLCE phases, which is not C3 invariant.)

Bonds
-----
When the cluster lists its tetrahedra, the bonds are the six pairs of every tetrahedron, never
"every pair of cluster sites at nearest-neighbour distance": the latter adds bonds of tetrahedra
outside the cluster (around hexagonal rings, from order 5) and breaks the linked-cluster property.

For dipole-octupole Kramers doublets (Ce2Zr2O7, Ce2Hf2O7) pass ``dipole_octupole=True``: no bond
phase (g_ab = 1), a uniform real XYZ model.
"""

from __future__ import annotations

import cmath
import itertools
import logging
from typing import Iterable, Optional, Sequence

import numpy as np

from ..ed.disorder import add_transverse_field
from ..ed.operator import SpinHalfOperator, OP_SP, OP_SM, OP_SZ
from .cluster import ClusterData

__all__ = [
    "build_pyrochlore_operator",
    "build_pyrochlore_observables",
    "cluster_bonds",
    "sublattice_symmetries",
    "dedup_plan",
    "PYROCHLORE_OBSERVABLES",
    "BOND_CLASS_KEYS",
]

# Local z-axes of the four pyrochlore sublattices ([111]-type body diagonals).
_Z_LOCAL = np.array(
    [
        [1, 1, 1],
        [1, -1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
    ],
    dtype=float,
) / np.sqrt(3.0)

_GAMMA = np.exp(1j * 2 * np.pi / 3)
_NON_KRAMERS = np.array(
    [
        [0, 1, _GAMMA, _GAMMA**2],
        [1, 0, _GAMMA**2, _GAMMA],
        [_GAMMA, _GAMMA**2, 0, 1],
        [_GAMMA**2, _GAMMA, 1, 0],
    ],
    dtype=complex,
)

# Q = sum_i (a_s S^x_i + b_s S^y_i) over sites i of sublattice s (see module docstring).
_Q_WEIGHTS = {0: (0.0, 0.0), 1: (2 / np.sqrt(3.0), 0.0),
              2: (-1 / np.sqrt(3.0), -1.0), 3: (-1 / np.sqrt(3.0), 1.0)}

BOND_CLASS_KEYS = ("zz_apex", "zz_kag", "pm_apex", "pm_kag", "pmpm_apex", "pmpm_kag")

#: Observables :func:`build_pyrochlore_observables` knows. All are extensive (cluster sums);
#: their NLCE sums are per site. ``magnetization = -dH/dh``, ``Q = -dH/dhQ``,
#: ``<bond class> = dH/dJ_<class>`` (so <O> = dF/dJ by Hellmann-Feynman).
PYROCHLORE_OBSERVABLES = ("magnetization", "m_apex", "m_kag", "Q") + BOND_CLASS_KEYS


def _unit(field_dir) -> np.ndarray:
    v = np.asarray(field_dir, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cluster_bonds(cluster: ClusterData) -> list:
    """Undirected bonds (i, j), i < j: the pairs of every tetrahedron when the cluster lists them,
    else the ``edges`` section."""
    if cluster.tetrahedra:
        bonds = set()
        for tet in cluster.tetrahedra:
            for a, b in itertools.combinations(tet, 2):
                bonds.add((min(a, b), max(a, b)))
        extra = {(min(a, b), max(a, b)) for a, b in cluster.edges} - bonds
        if extra:
            logging.getLogger(__name__).warning(
                "cluster %s: %d edge(s) join sites of different cluster tetrahedra without "
                "belonging to one (a tetrahedron outside the cluster); they are NOT bonds of the "
                "cluster and are ignored. Regenerate the cluster set.",
                cluster.cluster_id, len(extra))
        return sorted(bonds)
    return sorted({(min(a, b), max(a, b)) for a, b in cluster.edges})


def _bond_class(sa: int, sb: int) -> str:
    return "apex" if (sa == 0 or sb == 0) else "kag"


def _pp_phase(sa: int, sb: int, dipole_octupole: bool) -> complex:
    return 1.0 if dipole_octupole else complex(_NON_KRAMERS[sa, sb])


def build_pyrochlore_operator(
    cluster: ClusterData,
    Jxx: float,
    Jyy: float,
    Jzz: float,
    h: float = 0.0,
    field_dir=(1, 1, 1),
    dipole_octupole: bool = False,
    dJ: dict | None = None,
    hQ: float = 0.0,
    h_transverse=None,
) -> SpinHalfOperator:
    """Construct the in-memory pyrochlore operator for ``cluster``.

    ``dJ`` (optional) adds bond-class increments: keys ``'zz_apex'``, ``'zz_kag'``, ``'pm_apex'``,
    ``'pm_kag'``, ``'pmpm_apex'``, ``'pmpm_kag'``, added to Jzz, Jpm, Jpmpm on bonds that touch
    sublattice 0 (apex) or join two of 1, 2, 3 (kagome).
    ``hQ`` (optional) adds -hQ * Q, the field conjugate to the trigonal quadrupole Q.
    ``h_transverse`` (optional) adds -sum_i (Re t_i S^x_i + Im t_i S^y_i) in the local frames,
    ``t_i = Delta_i exp(i phi_i)``: one complex number for every site, or one per site.
    """
    op = SpinHalfOperator(cluster.n_sites)
    dJ = dJ or {}
    unknown = set(dJ) - set(BOND_CLASS_KEYS)
    if unknown:
        raise ValueError(f"unknown bond-class keys {sorted(unknown)}; use {BOND_CLASS_KEYS}")

    Jpm = -(Jxx + Jyy) / 4.0
    Jpmpm = (Jxx - Jyy) / 4.0
    n = _unit(field_dir)

    for i in range(cluster.n_sites):
        sub = cluster.sublattice[i]
        op.add_single(OP_SZ, i, -h * float(np.dot(n, _Z_LOCAL[sub])))
        if hQ:
            # -hQ (a S^x + b S^y) = -hQ [ (a - i b)/2 S^+ + (a + i b)/2 S^- ]
            a, b = _Q_WEIGHTS[sub]
            if a or b:
                op.add_single(OP_SP, i, -hQ * (a - 1j * b) / 2)
                op.add_single(OP_SM, i, -hQ * (a + 1j * b) / 2)
    if h_transverse is not None:
        add_transverse_field(op, h_transverse)

    for i, j in cluster_bonds(cluster):
        sa, sb = cluster.sublattice[i], cluster.sublattice[j]
        cls = _bond_class(sa, sb)
        Jzz_b = Jzz + dJ.get("zz_" + cls, 0.0)
        Jpm_b = Jpm + dJ.get("pm_" + cls, 0.0)
        c_mm = (Jpmpm + dJ.get("pmpm_" + cls, 0.0)) * _pp_phase(sa, sb, dipole_octupole)
        op.add_two(OP_SZ, i, OP_SZ, j, Jzz_b)
        op.add_two(OP_SP, i, OP_SM, j, -Jpm_b)
        op.add_two(OP_SM, i, OP_SP, j, -Jpm_b)
        op.add_two(OP_SP, i, OP_SP, j, np.conj(c_mm))
        op.add_two(OP_SM, i, OP_SM, j, c_mm)
    return op


def build_pyrochlore_observables(
    cluster: ClusterData,
    names: Sequence[str],
    field_dir=(1, 1, 1),
    dipole_octupole: bool = False,
) -> dict:
    """Extensive observables of ``cluster`` as SpinHalfOperators (see PYROCHLORE_OBSERVABLES)."""
    unknown = [x for x in names if x not in PYROCHLORE_OBSERVABLES]
    if unknown:
        raise ValueError(f"unknown pyrochlore observable(s) {unknown}; known: {PYROCHLORE_OBSERVABLES}")
    out = {}
    n = _unit(field_dir)
    N = cluster.n_sites
    bonds = cluster_bonds(cluster)
    for name in names:
        op = SpinHalfOperator(N)
        if name == "magnetization":
            for i in range(N):
                op.add_single(OP_SZ, i, float(np.dot(n, _Z_LOCAL[cluster.sublattice[i]])))
        elif name in ("m_apex", "m_kag"):
            want_apex = name == "m_apex"
            for i in range(N):
                if (cluster.sublattice[i] == 0) == want_apex:
                    op.add_single(OP_SZ, i, 1.0)
        elif name == "Q":
            for i in range(N):
                a, b = _Q_WEIGHTS[cluster.sublattice[i]]
                if a or b:
                    op.add_single(OP_SP, i, (a - 1j * b) / 2)
                    op.add_single(OP_SM, i, (a + 1j * b) / 2)
        else:
            kind, cls = name.split("_")
            for i, j in bonds:
                sa, sb = cluster.sublattice[i], cluster.sublattice[j]
                if _bond_class(sa, sb) != cls:
                    continue
                if kind == "zz":
                    op.add_two(OP_SZ, i, OP_SZ, j, 1.0)
                elif kind == "pm":
                    op.add_two(OP_SP, i, OP_SM, j, -1.0)
                    op.add_two(OP_SM, i, OP_SP, j, -1.0)
                else:  # pmpm
                    g = _pp_phase(sa, sb, dipole_octupole)
                    op.add_two(OP_SP, i, OP_SP, j, np.conj(g))
                    op.add_two(OP_SM, i, OP_SM, j, g)
        out[name] = op
    return out


# ----------------------------------------------------------------------------- symmetries


def _template(sub_of_site: Sequence[int]) -> ClusterData:
    """One tetrahedron whose site i carries sublattice ``sub_of_site[i]``."""
    cd = ClusterData(cluster_id=0, order=1, multiplicity=1.0, n_sites=4)
    cd.sublattice = {i: int(s) for i, s in enumerate(sub_of_site)}
    cd.tetrahedra = [(0, 1, 2, 3)]
    cd.edges = list(itertools.combinations(range(4), 2))
    return cd


def _terms(op: SpinHalfOperator) -> dict:
    """{(ops, sites): coeff} with a charge q = #S^+ - #S^- per term."""
    d: dict = {}
    for o, s, c in op.single:
        d[((o,), (s,))] = d.get(((o,), (s,)), 0) + c
    for o1, s1, o2, s2, c in op.two:
        k = ((o1, o2), (s1, s2))
        d[k] = d.get(k, 0) + c
    return d


def _charge(ops) -> int:
    return sum(1 if o == OP_SP else (-1 if o == OP_SM else 0) for o in ops)


def _maps_onto(pairs: list, tol: float = 1e-9) -> bool:
    """Is there (conj, theta) with c1 = f(c0) exp(i q theta) for every (ops, c0, c1) in pairs?"""
    scale = max([abs(c) for _o, c0, c1 in pairs for c in (c0, c1)] + [1e-300])
    for conj in (False, True):
        f = (lambda z: np.conj(z)) if conj else (lambda z: z)
        anchor = next(((q, c0, c1) for q, c0, c1 in pairs if q != 0 and abs(c0) > tol * scale), None)
        thetas = [0.0]
        if anchor is not None:
            q, c0, c1 = anchor
            if abs(abs(c1) - abs(c0)) > tol * scale:
                continue
            base = cmath.phase(c1 / f(c0))
            thetas = [(base + 2 * np.pi * k) / q for k in range(abs(q))]
        for th in thetas:
            if all(abs(c1 - f(c0) * cmath.exp(1j * q * th)) <= tol * scale for q, c0, c1 in pairs):
                return True
    return False


def sublattice_symmetries(params: dict, observables: Sequence[str] = (),
                          trivial_only: bool = False) -> list:
    """Sublattice permutations pi under which relabelling every site's sublattice s -> pi(s) maps
    the Hamiltonian ``build_pyrochlore_operator(**params)`` -- and every listed observable -- onto
    itself up to ONE global transformation V = exp(i theta S^z_tot) or V K (K = complex conjugation
    in the S^z basis). Every cluster Hamiltonian is a sum of the one-site and one-bond terms of a
    single tetrahedron, so checking the four sites and six bonds of one tetrahedron is exact, and
    clusters whose colourings differ by such a pi have identical spectra and thermal averages.

    ``trivial_only``: require V = 1 (no phase, no conjugation).
    """
    obs_kw = {k: params[k] for k in ("field_dir", "dipole_octupole") if k in params}
    t0 = _template(range(4))
    base_ops = [build_pyrochlore_operator(t0, **params)]
    base_ops += list(build_pyrochlore_observables(t0, observables, **obs_kw).values())
    base_terms = [_terms(o) for o in base_ops]
    good = []
    for perm in itertools.permutations(range(4)):
        t1 = _template(perm)
        ops1 = [build_pyrochlore_operator(t1, **params)]
        ops1 += list(build_pyrochlore_observables(t1, observables, **obs_kw).values())
        pairs = []
        for d0, op1 in zip(base_terms, ops1):
            d1 = _terms(op1)
            for k in set(d0) | set(d1):
                pairs.append((_charge(k[0]), complex(d0.get(k, 0)), complex(d1.get(k, 0))))
        if trivial_only:
            scale = max([abs(c) for _q, a, b in pairs for c in (a, b)] + [1e-300])
            ok = all(abs(b - a) <= 1e-9 * scale for _q, a, b in pairs)
        else:
            ok = _maps_onto(pairs)
        if ok:
            good.append(tuple(perm))
    return good


def dedup_plan(params: dict, observables: Sequence[str] = ()) -> tuple:
    """(mode, perms) for the cluster generator.

    ``("topology", [])`` when every one-site and one-bond term is independent of the sublattice
    labels (H, and each observable, is a function of the site graph alone: XXZ in zero field);
    otherwise ``("colored", perms)`` with the exact sublattice symmetries to merge."""
    if len(sublattice_symmetries(params, observables, trivial_only=True)) == 24:
        return "topology", []
    return "colored", sublattice_symmetries(params, observables)
