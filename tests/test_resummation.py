"""Series acceleration (qed_nlce.core.resummation): Euler and Wynn against series with known sums."""
from __future__ import annotations

import numpy as np
import pytest

from qed_nlce.core.resummation import (euler_sum, euler_weights, partial_sums_from_orders, resum,
                                       wynn_epsilon)


def _partial(terms):
    return np.cumsum(np.asarray(terms, dtype=float), axis=0)


def test_euler_weights_are_binomial_sums():
    # w_j = sum_{p=j}^{l-1} C(p, j) / 2^(p+1):  l = 3 -> (7/8, 1/2, 1/8)
    np.testing.assert_allclose(euler_weights(3), [7 / 8, 1 / 2, 1 / 8])
    np.testing.assert_allclose(euler_weights(1), [1 / 2])


def test_euler_accelerates_ln2():
    terms = [(-1) ** k / (k + 1) for k in range(6)]          # 1 - 1/2 + ... - 1/6
    S = _partial(terms)
    est = euler_sum(S, 3)
    assert abs(est - np.log(2)) < 1e-3                         # 0.69375 vs 0.693147
    assert abs(est - np.log(2)) < 0.2 * abs(S[-1] - np.log(2))
    # The earlier implementation (plain forward differences of the signed terms) gave 0.7187.
    assert abs(est - 0.71875) > 0.02


def test_euler_regular_on_converged_sequence():
    S = np.full((6, 4), 2.5)
    np.testing.assert_allclose(euler_sum(S, 3), 2.5)


def test_euler_alternating_geometric():
    x = 0.8
    terms = [(-x) ** k for k in range(10)]
    est = euler_sum(_partial(terms), 6)
    assert abs(est - 1 / (1 + x)) < 0.02 * abs(_partial(terms)[-1] - 1 / (1 + x))


def test_wynn_exact_on_geometric():
    # One cycle (Shanks / Aitken) is exact for a geometric series.
    for q in (0.5, -0.7, 1.3):
        S = _partial([q ** k for k in range(3)])
        assert wynn_epsilon(S, 1) == pytest.approx(1 / (1 - q), rel=1e-12)


def test_wynn_two_cycles_exact_on_two_geometric_components():
    terms = [0.5 ** k + 3 * (-0.3) ** k for k in range(5)]
    assert wynn_epsilon(_partial(terms), 2) == pytest.approx(2 + 3 / 1.3, rel=1e-10)


def test_wynn_uses_the_last_terms_only():
    # A garbage first partial sum must not affect a 1-cycle estimate built from the last three.
    S = _partial([0.5 ** k for k in range(5)])
    S2 = S.copy(); S2[0] = 1e6
    assert wynn_epsilon(S2, 1) == pytest.approx(wynn_epsilon(S, 1))


def test_wynn_elementwise_fallback():
    S = np.array([[1.0, 1.0], [1.5, 1.0], [1.75, 1.0]])   # 2nd column already converged (0 diff)
    out = wynn_epsilon(S, 1)
    assert out[0] == pytest.approx(2.0)
    assert out[1] == pytest.approx(1.0)


def test_partial_sums_fill_missing_orders():
    orders, S = partial_sums_from_orders({0: np.array([1.0]), 2: np.array([0.5])})
    assert orders == [0, 1, 2]
    np.testing.assert_allclose(S[:, 0], [1.0, 1.0, 1.5])


def test_resum_dispatch():
    S = _partial([1.0, -0.5, 0.25, -0.125])
    assert resum(S, "direct") == pytest.approx(S[-1])
    assert resum(S, "auto") == pytest.approx(euler_sum(S, 3))
    with pytest.raises(ValueError):
        resum(S, "nonsense")
