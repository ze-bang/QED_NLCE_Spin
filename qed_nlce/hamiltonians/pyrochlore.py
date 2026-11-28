"""Build the pyrochlore spin-1/2 Hamiltonian for one cluster.

Ports the physics of the historical ``edlib.helper_cluster`` (XYZ /
non-Kramers quantum-spin-ice model in the local [111] frame + Zeeman)
directly into an in-memory :class:`~qed_nlce.ed.operator.SpinHalfOperator`,
so no ``Trans.dat`` / ``InterAll.dat`` round-trip or ``edlib`` import is
needed.

Model (local-frame, spin-1/2, op codes 0=S^+, 1=S^-, 2=S^z)::

    Jpm   = -(Jxx + Jyy) / 4
    Jpmpm =  (Jxx - Jyy) / 4
    gamma = exp(i 2 pi / 3)
    factor[a,b] = non-Kramers 4x4 bond phase (sublattice = id % 4)

For dipole-octupole Kramers doublets (Ce2Zr2O7, Ce2Hf2O7) the pseudospin
components tau^x and tau^z are both dipolar-z/octupolar and transform
trivially under the sublattice-dependent local frames, so the symmetry-
allowed nearest-neighbour Hamiltonian carries no gamma_ij bond phase: after
the global rotation about y that removes J_xz it is a uniform real XYZ
model.  Pass ``dipole_octupole=True`` to set factor[a,b] = 1.

    H = sum_{<ij>} [ Jzz S^z_i S^z_j
                     - Jpm (S^+_i S^-_j + S^-_i S^+_j)
                     + conj(Jpmpm*factor) S^+_i S^+_j
                     +      Jpmpm*factor  S^-_i S^-_j ]
        - sum_i h (field_dir . z_local[sub_i]) S^z_i
"""

from __future__ import annotations

import numpy as np

from ..ed.operator import SpinHalfOperator, OP_SP, OP_SM, OP_SZ
from .cluster import ClusterData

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


# Q = (2 S^x_1 - S^x_2 - S^x_3)/sqrt3 + (S^y_2 - S^y_3): per-site weights (a, b) of a S^x + b S^y, by sublattice.
_Q_WEIGHTS = {0: (0.0, 0.0), 1: (2 / np.sqrt(3.0), 0.0), 2: (-1 / np.sqrt(3.0), 1.0), 3: (-1 / np.sqrt(3.0), -1.0)}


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
) -> SpinHalfOperator:
    """Construct the in-memory pyrochlore operator for ``cluster``.

    ``dJ`` (optional) adds bond-class increments for parameter derivatives of the free energy:
    keys ``'zz_apex'``, ``'zz_kag'``, ``'pm_apex'``, ``'pm_kag'``, ``'pmpm_apex'``, ``'pmpm_kag'``, added to
    Jzz, Jpm, Jpmpm on bonds that touch sublattice 0 (apex) or join two of 1, 2, 3 (kagome).
    ``hQ`` (optional) adds -hQ * Q, the field conjugate to the trigonal quadrupole Q (per cell, local frames).
    """
    op = SpinHalfOperator(cluster.n_sites)
    dJ = dJ or {}

    Jpm = -(Jxx + Jyy) / 4.0
    Jpmpm = (Jxx - Jyy) / 4.0

    field_dir = np.asarray(field_dir, dtype=float)
    nrm = np.linalg.norm(field_dir)
    if nrm > 0:
        field_dir = field_dir / nrm

    # Zeeman: -h (field_dir . z_local[sub_i]) S^z_i
    for i in range(cluster.n_sites):
        sub = cluster.sublattice[i]
        local_field = h * float(np.dot(field_dir, _Z_LOCAL[sub]))
        op.add_single(OP_SZ, i, -local_field)
        if hQ:
            # -hQ (a S^x + b S^y) = -hQ [ (a - i b)/2 S^+ + (a + i b)/2 S^- ]
            a, b = _Q_WEIGHTS[sub]
            if a or b:
                op.add_single(OP_SP, i, -hQ * (a - 1j * b) / 2)
                op.add_single(OP_SM, i, -hQ * (a + 1j * b) / 2)

    # Exchange on each undirected bond (dedupe).
    seen = set()
    for a, b in cluster.edges:
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        i, j = key
        sa = cluster.sublattice[i]
        sb = cluster.sublattice[j]
        cls = 'apex' if (sa == 0 or sb == 0) else 'kag'
        Jzz_b = Jzz + dJ.get('zz_' + cls, 0.0)
        Jpm_b = Jpm + dJ.get('pm_' + cls, 0.0)
        Jpmpm_b = Jpmpm + dJ.get('pmpm_' + cls, 0.0)
        Jpmpm_ = Jpmpm_b if dipole_octupole else Jpmpm_b * _NON_KRAMERS[sa, sb]

        op.add_two(OP_SZ, i, OP_SZ, j, Jzz_b)
        op.add_two(OP_SP, i, OP_SM, j, -Jpm_b)
        op.add_two(OP_SM, i, OP_SP, j, -Jpm_b)
        op.add_two(OP_SP, i, OP_SP, j, np.conj(Jpmpm_))
        op.add_two(OP_SM, i, OP_SM, j, Jpmpm_)

    return op
