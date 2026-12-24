"""The series methods of the triangular sum (run/NLC_sum_triangular.py) on short sequences with known answers.

A series method extrapolates the partial sums S_0, S_1, ... of successive orders (S_0: single sites). The stored
estimates are exact: they were formed with fractions from the textbook formulas. Rows that are wrong today are listed
with their reason and the right value in ``WRONG_TODAY``.
"""
from __future__ import annotations

import numpy as np
import pytest

from qed_nlce.core.resummation import wynn_epsilon
from qed_nlce.run.NLC_sum_triangular import NLCExpansionTriangular

SEQUENCES = {
    "geometric": [1, 1.5, 1.75, 1.875],                          # limit 2
    "converged": [3, 3, 3, 3],
    "converged late": [1, 2, 2, 2],
    "general": [1, 2, 2.5, 2.9, 3.0, 3.2, 3.25],
}

# The estimates from the first 2, 3, 4, ... sums of each sequence.
STORED = {
    "euler_resummation": {
        "geometric": [1.5, 1.4375, 1.71875],
        "converged": [3, 3, 3],
        "converged late": [2, 1.75, 2],
        "general": [2, 1.875, 2.475, 2.825, 2.925, 3.09375],     # acts on the last two terms (three from six sums on)
    },
    "wynn_epsilon": {
        "geometric": [1.5, 2, 2],
        "converged": [3, 3, 3],
        "converged late": [2, 2, 2],
        "general": [2, 3, 3, 93 / 28, 93 / 28, 1127 / 340],
    },
    "wynn_epsilon_multi_start": {
        "geometric": [1.5, 2, 2],
        "converged": [3, 3, 3],
        "converged late": [2, 2, 2],
        "general": [2, 3, 3.75, 93 / 28, 1897 / 600, 3.29],
    },
    "brezinski_theta": {
        "geometric": [1.5, 2, 2],
        "converged": [3, 3, 3],
        "converged late": [2, 3, 3],
        "general": [2, 3, 3, 93 / 28, 93 / 28, 1127 / 340],
    },
    "iterated_aitken": {
        "geometric": [1.5, 2, 2],
        "converged": [3, 3, 3],
        "converged late": [2, 2, 2],
        "general": [2, 3, 4.5, 669 / 178, 3059 / 1110, 385279321 / 131837290],
    },
    "pade_approximant": {
        "geometric": [2, 2, 1.875],                              # singular with four sums: gives the last sum
        "converged": [3, 3, 3],
        "converged late": [2, 2, 2],
        "general": [2, 3, 3.6, 93 / 28, 355 / 108, 1127 / 340],  # with 3, 5, 7 sums the same estimate as Wynn's
    },
}

# Wrong today: (method, sequence, number of sums) -> the right value.
#   - An even number of sums, that is an odd highest order. Wynn's method needs an odd number, so one sum stays out. The
#     class leaves out the last one, so the highest order never counts. Right is to leave out the first one, as
#     qed_nlce.core.resummation.wynn_epsilon does. brezinski_theta is the same table under another name.
#   - wynn_epsilon_multi_start is the median of Wynn's estimates from S_0 on, S_1 on, and so on: with four sums or more,
#     every second one of them has an even number of sums and the same fault.
#   - brezinski_theta after two equal sums: the reciprocal of their difference does not exist, and the method puts the
#     sum itself in its place. Right is the value the sequence has reached.
WRONG_TODAY = {
    ("wynn_epsilon", "general", 4): 4.5,
    ("wynn_epsilon", "general", 6): 3.29,
    ("brezinski_theta", "general", 4): 4.5,
    ("brezinski_theta", "general", 6): 3.29,
    ("brezinski_theta", "converged late", 3): 2,
    ("brezinski_theta", "converged late", 4): 2,
    ("wynn_epsilon_multi_start", "general", 4): 4.5,
    ("wynn_epsilon_multi_start", "general", 5): 91 / 30,
    ("wynn_epsilon_multi_start", "general", 6): 3.045,
    ("wynn_epsilon_multi_start", "general", 7): 1127 / 340,
}


def series_method(name):
    return getattr(NLCExpansionTriangular("", "", temp_points=[1.0]), name)


@pytest.mark.parametrize("method", sorted(STORED))
def test_estimates_from_short_sequences(method):
    """Number by number, and as the program calls the methods: one row per order, one column per temperature."""
    run, rows = series_method(method), STORED[method]
    for n in range(2, 8):
        names = [name for name in rows if len(rows[name]) > n - 2]
        want = [rows[name][n - 2] for name in names]
        assert [float(run([float(s) for s in SEQUENCES[name][:n]])) for name in names] == pytest.approx(want, rel=1e-12)
        table = np.array([SEQUENCES[name][:n] for name in names], dtype=float).T
        np.testing.assert_allclose(run(table), want, rtol=1e-12, err_msg=f"{names}, {n} sums")


def test_right_values_of_the_wrong_rows():
    """The right values listed above are those of the shared Wynn method, and the stored rows do not equal them yet:
    once a method is repaired, its row takes the right value and leaves the list."""
    for (method, name, n), right in WRONG_TODAY.items():
        sums = SEQUENCES[name][:n]
        starts = range(n - 2) if method == "wynn_epsilon_multi_start" else [0]
        assert np.median([wynn_epsilon(sums[k:]) for k in starts]) == pytest.approx(right, rel=1e-12)
        assert STORED[method][name][n - 2] != pytest.approx(right, rel=1e-6), (method, name, n)


@pytest.mark.parametrize("method", sorted(set(STORED) - {"brezinski_theta"}))
def test_a_hundredth_of_the_sums_gives_a_hundredth_of_the_estimate(method):
    run = series_method(method)
    for n in range(2, 8):
        sums = np.array(SEQUENCES["general"][:n])[:, None]
        np.testing.assert_allclose(100 * run(sums / 100), run(sums), rtol=1e-12)


def test_brezinski_gives_a_plain_sum_when_the_sums_are_small():
    """Wrong today: brezinski_theta replaces every table entry above 100 x the largest sum. The first column holds
    the reciprocals of the differences, which are large when the sums are small, so small sums (a specific heat in
    units of k_B at high temperature, say) come back as they are: the last one, or the last but one when their number
    is even. The estimate therefore depends on the units. Right is a hundredth of the estimate for the hundredfold
    sums, for example 0.03 instead of 0.025 from 0.01, 0.02, 0.025."""
    small = np.array(SEQUENCES["general"]) / 100
    run = series_method("brezinski_theta")
    assert [run(small[:n]) for n in range(3, 8)] == [small[2], small[2], small[4], small[4], small[6]]
