"""Series acceleration for NLCE partial sums (shared by every summation kernel).

The NLCE result to order ``n`` is the partial sum ``S_n = sum_{k<=n} a_k`` of the order-by-order
contributions ``a_k`` (``a_k`` = sum over clusters of order ``k`` of ``L(c) W(c)``). The partial
sums arrive as an array ``partial_sums[k]`` (scalar or array-valued, e.g. one value per
temperature).

Euler transformation
--------------------
For a series ``sum_k a_k`` the Euler (E, 1) transform is

    sum_k a_k = sum_{p>=0} 2^-(p+1) sum_{j=0}^{p} C(p, j) a_j ,

an identity for every convergent series; written for an alternating series
``a_k = (-1)^k u_k`` it is the familiar ``sum_p (-1)^p Delta^p u_0 / 2^(p+1)``. In NLCE practice
(Rigol, Bryant, Singh, PRE 75, 061118 (2007); Tang, Khatami, Rigol, CPC 184, 557 (2013)) the first
orders are summed directly and the transform is applied to the last ``l`` terms only, truncated at
``p = l - 1``:

    S^Euler = S_{n-l} + sum_{p=0}^{l-1} 2^-(p+1) sum_{j=0}^{p} C(p, j) a_{n-l+1+j} .

The weights of the binomial sums are POSITIVE; the forward differences ``Delta^p`` belong to the
sign-stripped ``u_k``, not to the signed ``a_k``. (Applying plain forward differences of ``a_k``
with weights ``2^-(p+1)``, as an earlier version of this package did, sums the series
``sum_j 3^-(j+1) a_j`` instead and is not a summation method at all.)

Wynn epsilon algorithm
----------------------
``eps_{-1}^{(i)} = 0``, ``eps_0^{(i)} = S_i``,
``eps_{k+1}^{(i)} = eps_{k-1}^{(i+1)} + 1 / (eps_k^{(i+1)} - eps_k^{(i)})``. The even columns are
the estimates. With ``c`` cycles the estimate is ``eps_{2c}^{(n-2c)}``, built from the LAST
``2c + 1`` partial sums (Tang, Khatami, Rigol, Sec. 4.2). Element-wise: where a denominator
vanishes the estimate falls back to the highest cycle that is still finite at that element, and
ultimately to the bare partial sum.
"""

from __future__ import annotations

from math import comb
from typing import Optional

import numpy as np

__all__ = [
    "euler_sum",
    "euler_weights",
    "wynn_epsilon",
    "partial_sums_from_orders",
    "resum",
    "METHODS",
]

METHODS = ("direct", "euler", "wynn")


def partial_sums_from_orders(by_order: dict, min_order: Optional[int] = None,
                             max_order: Optional[int] = None) -> tuple[list, np.ndarray]:
    """``{order: contribution}`` -> (orders, cumulative partial sums), one row per order.

    Every order between the smallest and the largest present appears (a missing order
    contributes zero), so the row index is the order offset from ``min_order``."""
    if not by_order:
        raise ValueError("no orders to sum")
    lo = min(by_order) if min_order is None else int(min_order)
    hi = max(by_order) if max_order is None else int(max_order)
    ref = np.asarray(next(iter(by_order.values())), dtype=float)
    orders, rows = [], []
    acc = np.zeros_like(ref)
    for k in range(lo, hi + 1):
        if k in by_order:
            acc = acc + np.asarray(by_order[k], dtype=float)
        orders.append(k)
        rows.append(acc.copy())
    return orders, np.asarray(rows)


def euler_weights(l: int) -> np.ndarray:
    """Weight of each of the last ``l`` terms in the truncated Euler transform:
    w_j = sum_{p=j}^{l-1} C(p, j) / 2^(p+1)."""
    return np.array([sum(comb(p, j) / 2.0 ** (p + 1) for p in range(j, l)) for j in range(l)])


def euler_sum(partial_sums, n_terms: int = 3) -> np.ndarray:
    """Euler-transformed estimate from ``partial_sums`` (rows = consecutive orders).

    The last ``n_terms`` increments are transformed, everything before them is summed
    directly. ``n_terms`` is clipped to the number of available increments."""
    S = np.asarray(partial_sums, dtype=float)
    n = S.shape[0]
    if n == 0:
        raise ValueError("empty sequence")
    if n == 1:
        return S[0].copy()
    l = int(max(1, min(n_terms, n - 1)))
    a = np.diff(S, axis=0)[-l:]                      # the last l increments
    base = S[n - 1 - l]
    w = euler_weights(l)
    return base + np.tensordot(w, a, axes=(0, 0))


def wynn_epsilon(partial_sums, cycles: Optional[int] = None) -> np.ndarray:
    """Wynn epsilon estimate with ``cycles`` cycles from the last ``2 * cycles + 1`` partial sums.

    ``cycles=None`` uses the most the sequence supports. Element-wise fallback to fewer cycles
    (and finally the bare last partial sum) wherever a denominator vanishes or the estimate is
    not finite."""
    S = np.asarray(partial_sums, dtype=float)
    n = S.shape[0]
    if n == 0:
        raise ValueError("empty sequence")
    max_cycles = (n - 1) // 2
    c = max_cycles if cycles is None else int(min(max(cycles, 0), max_cycles))
    best = S[-1].copy()
    if c == 0:
        return best
    seq = S[n - (2 * c + 1):]
    m = seq.shape[0]
    prev = np.zeros((m + 1,) + seq.shape[1:])        # eps_{-1}
    cur = seq.copy()                                 # eps_0
    scale = np.max(np.abs(seq), axis=0) + 1e-300
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for k in range(1, 2 * c + 1):
            diff = cur[1:] - cur[:-1]
            tiny = np.abs(diff) <= 1e-14 * scale
            nxt = prev[1:cur.shape[0]] + 1.0 / np.where(tiny, np.nan, diff)
            prev, cur = cur, nxt
            if k % 2 == 0:
                est = cur[-1]                         # eps_k from the last k+1 sums
                ok = np.isfinite(est) & (np.abs(est) <= 1e3 * scale)
                best = np.where(ok, est, best)
            # NaNs propagate; later cycles at an element whose table broke keep the last good one.
    return best


def resum(partial_sums, method: str = "euler", *, euler_terms: int = 3,
          wynn_cycles: Optional[int] = 2) -> np.ndarray:
    """Dispatch: ``direct`` (last partial sum), ``euler``, ``wynn``."""
    m = str(method).lower()
    aliases = {"none": "direct", "bare": "direct", "auto": "euler", "wynn_multi": "wynn"}
    m = aliases.get(m, m)
    S = np.asarray(partial_sums, dtype=float)
    if m == "direct":
        return S[-1].copy()
    if m == "euler":
        return euler_sum(S, euler_terms)
    if m == "wynn":
        return wynn_epsilon(S, wynn_cycles)
    raise ValueError(f"unknown resummation method {method!r}; use one of {METHODS}")
