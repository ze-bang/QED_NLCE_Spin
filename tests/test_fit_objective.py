"""The score of the triangular fit (``calc_chi_squared``) on a curve that is known in advance.

The score is the sum over the data sets of weight x the sum over temperatures of (data - curve)^2. No cluster is
diagonalized: the ``qed-nlce`` command line that the fit starts goes through the real parser, and a stand-in for the
run stores ``known_curve`` in ``nlce.h5``. That curve depends on everything the fit and the data decide (couplings, g
factors, order, field, its direction, temperatures), so a value that is lost, swapped or rounded on the way changes the
score. The numbers are exact in binary, so most scores are compared with ``==``.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from qed_nlce import cli  # noqa: E402
from qed_nlce.analysis import nlc_fit_triangular as fit  # noqa: E402
from qed_nlce.results import H5_NAME, ResultsFile, point_key  # noqa: E402

FIXED = {"max_order": 2, "field_dir": [0, 0, 1], "temp_min": 0.5, "temp_max": 10.0, "temp_bins": 4}
T = np.array([0.625, 1.25, 2.75, 8.0])
NAMES = {"xxz_j1j2": ("J1", "J2", "Jz_ratio"), "kitaev": ("J1", "J2", "Gamma", "Gamma_prime"),
         "anisotropic": ("Jzz", "Jpm", "Jpmpm", "Jzpm", "J2")}


def known_curve(temps, *, model, max_order=2, h=0.0, field_dir=(0, 0, 1), g_ab=2.0, g_c=2.0, **options):
    """A polynomial in T with the model's couplings as coefficients: the first one times T, the next times T^2 and so
    on. Its constant is the order plus h (g_ab (x - y) + g_c z) for a field h along (x, y, z)."""
    x, y, z = field_dir
    constant = max_order + h * (g_ab * (x - y) + g_c * z)
    return np.polyval([*(options[name] for name in reversed(NAMES[model])), constant], temps)


class KnownRun:
    """In the place of ``NLCEWorkflow``: writes ``known_curve`` as the run's one point."""

    def __init__(self, geometry, pipeline, args, points):
        (self.point,) = points

    def run(self):
        args = self.point.args
        assert args.SI_units                                     # the data are in J/(mol K)
        temps = np.loadtxt(args.temp_points_file)
        ResultsFile(os.path.join(args.base_dir, H5_NAME), "geometry").write_point(
            point_key(vars(args)), params=self.point.params, args=vars(args),
            data={"T": temps, "specific_heat": {"value": known_curve(temps, **vars(args))}})
        return 0


@pytest.fixture(autouse=True)
def known_runs(monkeypatch):
    real_run = subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] != sys.executable:                             # git, for the commit stored in nlce.h5
            return real_run(cmd, **kwargs)
        options = cmd[next(i for i, word in enumerate(cmd) if word.startswith("--")):]
        code = cli.main(["--geometry=triangular_triangle", "--pipeline=full_ed", *options])
        if code:
            raise subprocess.CalledProcessError(code, cmd, stderr=b"a cluster failed")

    monkeypatch.setattr(cli, "NLCEWorkflow", KnownRun)
    monkeypatch.setattr(fit.subprocess, "run", run)


# ------------------------------------------------------------------------------------------- several data sets

COUPLINGS = [2.0, 0.25, 0.125, -0.5]                             # Jzz, Jpm, Jpmpm, Jzpm
ANISOTROPIC = {"model": "anisotropic", **dict(zip(NAMES["anisotropic"], [*COUPLINGS, 0.0]))}


def data_sets(shifts):
    """Three data sets on their curves, moved by ``shifts``. The first names no field (0), the second one along its
    own direction. The third has no direction (that of ``FIXED``), no weight (1) and its own window, which leaves out
    its first and last temperature."""
    tilted = {"h": 2.5, "field_dir": [0.5, 0.25, 1.0]}
    curves = [known_curve(T, **ANISOTROPIC), known_curve(T, **ANISOTROPIC, **tilted),
              known_curve(T, **ANISOTROPIC, h=1.25) + [50.0, 0.0, 0.0, 50.0]]
    more = [{"weight": 2.0}, {"weight": 0.5, **tilted}, {"h": 1.25, "temp_min": 1.25, "temp_max": 2.75}]
    return [{"temp": T, "spec_heat": curve + shift, **m} for curve, shift, m in zip(curves, shifts, more)]


@pytest.mark.parametrize("parallel", [False, True])
def test_data_on_the_curves_score_zero(parallel, tmp_path):
    fixed = {**FIXED, "model": "anisotropic", "parallel_fields": parallel}
    assert fit.calc_chi_squared(COUPLINGS, fixed, data_sets([0.0, 0.0, 0.0]), str(tmp_path)) == 0.0


SHIFTS = [[0.5, -0.25, 0.0, 1.0],                                # 0.25 + 0.0625 + 0 + 1 = 1.3125, weight 2
          0.5,                                                   # 4 x 0.25 = 1, weight 0.5
          [0.0, 0.0, 2.0, 0.0]]                                  # 4, weight 1


@pytest.mark.parametrize("parallel", [False, True])
def test_shifted_data_score_the_weighted_sum_of_squares(parallel, tmp_path):
    fixed = {**FIXED, "model": "anisotropic", "parallel_fields": parallel}
    assert fit.calc_chi_squared(COUPLINGS, fixed, data_sets(SHIFTS), str(tmp_path)) == 2.625 + 0.5 + 4.0


def test_failed_run_scores_1e10_times_its_weight(tmp_path, monkeypatch):
    run = KnownRun.run
    monkeypatch.setattr(KnownRun, "run", lambda self: 1 if self.point.args.h == 2.5 else run(self))
    fixed = {**FIXED, "model": "anisotropic"}
    assert fit.calc_chi_squared(COUPLINGS, fixed, data_sets(SHIFTS), str(tmp_path)) == 2.625 + 0.5e10 + 4.0


# ------------------------------------------------------------------------------------------- the parameter lists

HELD = {"fix_exchange": True, "fixed_Jzz": 2.0, "fixed_Jpm": 0.25, "fixed_Jpmpm": 0.125, "fixed_Jzpm": -0.5}

# what is fitted: (parameter list, settings of the fit, options its runs have to get)
PARAMETER_LISTS = {
    "J1_J2": ([2.0, 0.25], {}, {"model": "xxz_j1j2", "J1": 2.0, "J2": 0.25, "Jz_ratio": 1.0}),
    "J1_J2_at_a_ratio": (
        [2.0, 0.25], {"Jz_ratio": 0.75}, {"model": "xxz_j1j2", "J1": 2.0, "J2": 0.25, "Jz_ratio": 0.75}),
    "J1_J2_ratio": (
        [2.0, 0.25, 0.75], {"fit_Jz_ratio": True}, {"model": "xxz_j1j2", "J1": 2.0, "J2": 0.25, "Jz_ratio": 0.75}),
    "J_K_Gamma_Gammaprime": (                                    # K goes by the name J2
        COUPLINGS, {"model": "kitaev"}, {"model": "kitaev", **dict(zip(NAMES["kitaev"], COUPLINGS))}),
    "four_couplings_at_a_J2": (COUPLINGS, {"model": "anisotropic", "J2": 0.75}, {**ANISOTROPIC, "J2": 0.75}),
    "four_couplings_J2_g": (
        [*COUPLINGS, 0.75, 3.0], {"model": "anisotropic", "fit_J2": True, "fit_g_c": True},
        {**ANISOTROPIC, "J2": 0.75, "g_c": 3.0}),
    "g_at_given_couplings": (
        [3.0], {"model": "anisotropic", "fit_g_c": True, **HELD}, {**ANISOTROPIC, "g_c": 3.0}),
}


@pytest.mark.parametrize("name", PARAMETER_LISTS)
def test_parameters_reach_the_run_in_their_order(name, tmp_path):
    """One data set, 0.5 above its curve at one temperature. Each list ends with the width of the data set, here 0."""
    params, settings, options = PARAMETER_LISTS[name]
    data = [{"temp": T, "h": 1.25, "spec_heat": known_curve(T, h=1.25, **options) + [0.0, 0.5, 0.0, 0.0]}]
    fixed = {**FIXED, "fit_broadening": True, **settings}
    assert fit.calc_chi_squared([*params, 0.0], fixed, data, str(tmp_path)) == 0.25


def test_fitted_g_factor_and_widths(tmp_path):
    """The parameter list ends with the g factor and one Gaussian width per data set. On the grid 1, 2, ... 5 a width
    of 0.5 mixes each point of the curve C = T + constant with its neighbours at distance 1 and 2 (weights w1 and w2
    below). Beyond its ends the curve is continued with its last value, so both end points move by w1 + 2 w2 and the
    points next to them by w2. The first data set has width 0 and lies on its curve."""
    temps = np.arange(1.0, 6.0)
    couplings, g_factor, widths = [1.0, 0.0, 0.0, 0.0], 3.0, [0.0, 0.5]
    data = [{"temp": temps, "spec_heat": temps + 2.0, "h": 0.0},              # 2: the order
            {"temp": temps, "spec_heat": temps + 2.0 + 6.0, "h": 2.0}]        # 6: field 2 x g factor 3
    fixed = {**FIXED, "model": "anisotropic", "fit_g_c": True, "fit_broadening": True}
    norm = 1 + 2 * math.exp(-2) + 2 * math.exp(-8)
    w1, w2 = math.exp(-2) / norm, math.exp(-8) / norm               # exp(-distance^2 / (2 x 0.5^2)), normalized
    score = fit.calc_chi_squared([*couplings, g_factor, *widths], fixed, data, str(tmp_path))
    assert score == pytest.approx(2 * (w1 + 2 * w2) ** 2 + 2 * w2 ** 2, rel=1e-12)
