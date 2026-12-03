"""The models of the two built-in geometries written as ``spin_model/1`` lattice-form files, so that
``--model`` reproduces ``--geometry pyrochlore`` and ``--geometry triangular_triangle`` (same clusters, same
numbers), and the square-lattice Heisenberg model of the published site-expansion tables.

* :func:`pyrochlore_document`: the model of :mod:`qed_nlce.hamiltonians.pyrochlore` (local frames, non-Kramers
  bond phases or ``dipole_octupole``, field term ``-h (n . z_s) S^z``) on the FCC lattice with its 4-site
  tetrahedral basis; one bond type per pair of sublattices (``b01`` ... ``b23``, each with its up- and
  down-tetrahedron bond) and the plaquette types ``up`` and ``down``. ``--expansion up,down`` is the tetrahedron
  expansion of ``--geometry pyrochlore`` (order 0 = sites, order n = n tetrahedra, each bond in one tetrahedron).
* :func:`triangular_document`: ``--model xxz_j1j2`` of :mod:`qed_nlce.hamiltonians.triangular` (J1 S^z S^z +
  J1 Jz_ratio (S^x S^x + S^y S^y) on nearest neighbours, field ``-h g_c S^z``), with the plaquette type ``up``.
  ``--expansion up`` is ``--geometry triangular_triangle``. A J2 > 0 adds next-nearest-neighbour bonds, which lie
  in no up triangle: the triangle expansion refuses them (use ``site``).
* :func:`square_heisenberg_document`: H = J sum_<ij> S_i . S_j on the square lattice.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["pyrochlore_document", "triangular_document", "square_heisenberg_document"]

# down tetrahedron around sublattice 0 of the origin cell: sublattice b sits in cell DOWN[b]
_DOWN = [(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]


def _c(z: complex) -> list:
    return [float(np.real(z)), float(np.imag(z))]


def pyrochlore_document(Jxx: float = 1.0, Jyy: float = 1.0, Jzz: float = 1.0, h: float = 0.0,
                        field_dir=(1, 1, 1), dipole_octupole: bool = False, name: str = "pyrochlore") -> dict:
    from ..hamiltonians.pyrochlore import _NON_KRAMERS, _Z_LOCAL

    Jpm = -(Jxx + Jyy) / 4.0
    Jpmpm = (Jxx - Jyy) / 4.0
    n = np.asarray(field_dir, dtype=float)
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else n
    bonds, terms = {}, []
    for a in range(4):
        for b in range(a + 1, 4):
            g = f"b{a}{b}"
            d = [int(x - y) for x, y in zip(_DOWN[b], _DOWN[a])]
            bonds[g] = {"pairs": [[a, b, [0, 0, 0]], [a, b, d]]}
            c_mm = Jpmpm * (1.0 if dipole_octupole else complex(_NON_KRAMERS[a, b]))
            terms += [{"on": g, "ops": [["Sz", 0], ["Sz", 1]], "c": Jzz},
                      {"on": g, "ops": [["Sp", 0], ["Sm", 1]], "c": -Jpm, "hc": True},
                      {"on": g, "ops": [["Sm", 0], ["Sm", 1]], "c": _c(c_mm), "hc": True}]
    for s in range(4):
        hz = -h * float(np.dot(n, _Z_LOCAL[s]))
        if hz:
            terms.append({"on": "sites", "basis": [s], "field": [0.0, 0.0, hz]})
    return {
        "format": "spin_model/1", "name": name, "energy_unit": "K",
        "description": ("Pyrochlore spin-1/2 model of qed_nlce.hamiltonians.pyrochlore in the local [111] frames: "
                        "H = sum_<ij> [Jzz S^z_i S^z_j - Jpm (S^+_i S^-_j + h.c.) + Jpmpm (g_ab S^-_i S^-_j + h.c.)] "
                        "- h sum_i (n . z_i) S^z_i, Jpm = -(Jxx + Jyy)/4, Jpmpm = (Jxx - Jyy)/4, g_ab the bond phase "
                        f"of sublattices a, b. Jxx = {Jxx}, Jyy = {Jyy}, Jzz = {Jzz}, h = {h}, n = {list(n)}."),
        "lattice": {"vectors": [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
                    "basis": [{"pos": [0.0, 0.0, 0.0]}, {"pos": [0.0, 0.25, 0.25]},
                              {"pos": [0.25, 0.0, 0.25]}, {"pos": [0.25, 0.25, 0.0]}]},
        "cluster": {"supercell": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]},
        "bonds": bonds,
        "plaquettes": {"up": [[b, [0, 0, 0]] for b in range(4)],
                       "down": [[b, list(_DOWN[b])] for b in range(4)]},
        "terms": terms,
        "meta": {"params": {"Jxx": Jxx, "Jyy": Jyy, "Jzz": Jzz, "h": h, "field_dir": list(map(float, field_dir)),
                            "dipole_octupole": dipole_octupole}},
    }


def triangular_document(J1: float = 1.0, Jz_ratio: float = 1.0, h: float = 0.0, g_c: float = 2.0,
                        J2: float = 0.0, name: str = "triangular_xxz") -> dict:
    jxy = J1 * Jz_ratio
    bonds = {"nn": {"shell": 1}}
    terms = [{"on": "nn", "exchange": [jxy, jxy, J1]}]
    if J2:
        bonds["nnn"] = {"shell": 2}
        terms.append({"on": "nnn", "exchange": J2})
    if h:
        terms.append({"on": "sites", "field": [0.0, 0.0, -h * g_c]})
    return {
        "format": "spin_model/1", "name": name, "energy_unit": "K",
        "description": ("Triangular spin-1/2 model xxz_j1j2 of qed_nlce.hamiltonians.triangular: "
                        "H = J1 sum_<ij> [S^z_i S^z_j + Jz_ratio (S^x_i S^x_j + S^y_i S^y_j)] + J2 sum_<<ij>> S_i . S_j "
                        f"- h g_c sum_i S^z_i. J1 = {J1}, Jz_ratio = {Jz_ratio}, J2 = {J2}, h = {h}, g_c = {g_c}."),
        "lattice": {"vectors": [[1.0, 0.0], [0.5, math.sqrt(3) / 2]], "basis": [{"pos": [0.0, 0.0]}]},
        "cluster": {"L": [4, 4], "bc": "periodic"},
        "bonds": bonds,
        "plaquettes": {"up": [[0, [0, 0]], [0, [1, 0]], [0, [0, 1]]]},
        "terms": terms,
    }


def square_heisenberg_document(J: float = 1.0) -> dict:
    return {
        "format": "spin_model/1", "name": "square_heisenberg", "energy_unit": "J",
        "description": "Spin-1/2 Heisenberg model on the square lattice, H = J sum_<ij> S_i . S_j (nearest neighbours).",
        "lattice": {"vectors": [[1.0, 0.0], [0.0, 1.0]], "basis": [{"pos": [0.0, 0.0]}]},
        "cluster": {"L": [4, 4], "bc": "periodic"},
        "bonds": {"nn": {"shell": 1}},
        "terms": [{"on": "nn", "exchange": J}],
    }
