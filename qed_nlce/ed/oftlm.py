"""Large-cluster finite-temperature thermodynamics via QED's OFTLM.

For clusters too large to diagonalize densely, the Orthogonalized
Finite-Temperature Lanczos Method (Morita & Tohyama, PRR 2, 013205 (2020))
gives thermodynamics with a matrix-free Lanczos matvec: the N_V lowest states
are treated exactly (removing FTLM's low-T bias) and the stochastic trace covers
the rest. This module bridges an NLCE :class:`SpinHalfOperator` to a native
(C++ matvec) QED operator and runs OFTLM on the requested temperature grid.

The result is a :class:`ThermoResult` in the SAME shape as :func:`thermodynamics`
(from full-spectrum clusters), so the NLCE weight subtraction is uniform.
"""
from __future__ import annotations

import numpy as np

from .operator import SpinHalfOperator, OP_SP, OP_SM, OP_SZ
from .thermo import ThermoResult


def spinhalf_to_qed(op: SpinHalfOperator):
    """Build a native QED ``Operator`` (C++ matvec) from a SpinHalfOperator.

    qed >= 0.6: ``Operator(num_sites)`` (sites are spin-1/2; the ``spin`` argument is gone), a set
    bit is spin UP -- the operator codes keep their physical meaning, so spectra and thermodynamics
    are unchanged by that convention."""
    from qed import Operator, OP_SPLUS, OP_SMINUS
    from qed import OP_SZ as Q_SZ
    code = {OP_SP: OP_SPLUS, OP_SM: OP_SMINUS, OP_SZ: Q_SZ}
    qop = Operator(int(op.num_sites))
    for (o, site, c) in op.single:
        qop.add_one_body(code[int(o)], int(site), complex(c))
    for (o1, s1, o2, s2, c) in op.two:
        qop.add_two_body(code[int(o1)], int(s1),
                         code[int(o2)], int(s2), complex(c))
    return qop


def _oftlm_single(qop, T: np.ndarray, num_exact: int, num_samples: int,
                  krylov_dim: int, random_seed: int, use_symmetry: bool = True,
                  observables=None):
    """One OFTLM run -> (E, C, S) arrays on grid ``T`` (cluster totals, k_B = 1).

    qed >= 0.5: OFTLM is ``qed.thermal(method="ftlm", exact_states=N_V)``. With ``use_symmetry``
    every symmetry block is sampled on its own (``samples`` vectors and ``N_V`` exact lowest states
    PER BLOCK, recombined with the multiplicities) -- a better estimator than the old full-space
    run at the same budget; ``use_symmetry=False`` is the old one-block run."""
    import qed

    sym = qed.Symmetry.auto() if use_symmetry else qed.Symmetry.none()
    res = qed.thermal(qop, [float(t) for t in T], method="ftlm", sym=sym,
                      samples=int(num_samples), krylov=int(krylov_dim),
                      exact_states=int(num_exact), seed=int(random_seed),
                      observables=list(observables) if observables else None)
    Tout = np.asarray(res.T, dtype=np.float64)
    if Tout.shape != T.shape or not np.allclose(Tout, T, rtol=1e-12, atol=0):
        raise RuntimeError("qed.thermal returned a different temperature grid than requested")
    E = np.asarray(res.E, dtype=np.float64)
    C = np.asarray(res.C, dtype=np.float64)
    S = np.asarray(res.entropy, dtype=np.float64)
    O = (np.asarray(res.O, dtype=complex).real if observables
         else np.zeros((0, T.size)))
    return E, C, S, O


def oftlm_thermodynamics(
    op,
    temperatures: np.ndarray,
    *,
    num_exact: int = 8,
    num_samples: int = 20,
    krylov_dim: int = 100,
    random_seed: int = 1,
    num_seeds: int = 2,
    observables=None,
) -> ThermoResult:
    """OFTLM thermodynamics on the exact ``temperatures`` grid (full Hilbert
    space -- no Sz decomposition, so it works for Sz-broken clusters too and
    avoids the per-sector recombination).

    Resampled error estimate: the ``num_samples`` random-vector budget is
    SPLIT across ``num_seeds`` independent OFTLM runs (near cost-neutral --
    only the small exact-stage Lanczos repeats); the returned curves are
    the across-seed mean and ``std_error`` holds the standard error of
    that mean per quantity. NLCE weight subtraction amplifies a stochastic
    cluster's ABSOLUTE noise, so downstream kernels need this scale to
    judge whether a high-order weight is signal or noise (standard
    practice: Richter/Steinigeweg PRB 99, 144422; Schnack et al. PRR 2,
    013186 quantify FTLM accuracy via R-scaling).
    """
    T = np.asarray(temperatures, dtype=np.float64)
    # Runtime callers hand a native qed Operator directly (no middleman);
    # the oracle/test path may still pass a SpinHalfOperator.
    qop = spinhalf_to_qed(op) if isinstance(op, SpinHalfOperator) else op

    num_seeds = max(1, int(num_seeds))
    per_seed = max(1, int(num_samples) // num_seeds)

    Es, Cs, Ss, Os = [], [], [], []
    for k in range(num_seeds):
        # Deterministic, well-separated seed stream.
        seed_k = (int(random_seed) + 0x9E3779B9 * (k + 1)) & 0x7FFFFFFF
        if seed_k == 0:
            seed_k = 1
        E, C, S, O = _oftlm_single(qop, T, num_exact, per_seed,
                                   krylov_dim, seed_k, observables=observables)
        Es.append(E); Cs.append(C); Ss.append(S); Os.append(O)

    E = np.mean(Es, axis=0)
    C = np.mean(Cs, axis=0)
    S = np.mean(Ss, axis=0)
    O = np.mean(Os, axis=0)
    std_error = None
    if num_seeds >= 2:
        f = 1.0 / np.sqrt(num_seeds)
        std_error = {
            "energy":        np.std(Es, axis=0, ddof=1) * f,
            "specific_heat": np.std(Cs, axis=0, ddof=1) * f,
            "entropy":       np.std(Ss, axis=0, ddof=1) * f,
        }
        if O.shape[0]:
            std_error["observables"] = np.std(Os, axis=0, ddof=1) * f

    F = E - T * S
    with np.errstate(divide="ignore", invalid="ignore"):
        logZ = -F / T
    res = ThermoResult(T, E, C, S, F, logZ, std_error=std_error)
    res.observables = O
    return res
