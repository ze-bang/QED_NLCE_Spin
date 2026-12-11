"""Pyrochlore NLCE with a quenched random transverse field -Delta_i (cos phi_i S^x_i + sin phi_i S^y_i)
on every site, disorder-averaged cluster by cluster (qed_nlce/ed/disorder.py).

Without qed: the sampled splittings follow their densities; option checks; the site term's sign and
phase; the symmetry plan; the error propagation through the subtraction (against Monte Carlo
replicas of the noisy cluster averages).

With qed (end to end through the CLI):
* single sites: every order-0 sum is the mean of the analytic two-level results over the very
  realizations drawn (1e-10), and agrees with the quadrature over rho(Delta) within its error;
  orders 1 and 2 of a field-only model agree with it within their propagated errors;
* Delta = 0 is the clean run, file for file;
* the 16-site periodic cubic cluster with a uniform transverse field: the cluster Hamiltonian
  builder agrees with QED_Spin's own builder to machine precision, and the expansion agrees with
  its exact diagonalization where it has converged;
* high-temperature series C T^2 -> [clean value] + <Delta^2>/4 per site at every order;
* fixed phase: merging clusters by the sublattice symmetries kept by the plan changes nothing;
* the cache never replays a result for another seed.
"""
from __future__ import annotations

import glob
import itertools
import math
import os

import numpy as np
import pytest

from qed_nlce.ed.disorder import (add_transverse_field, cluster_rtf_spec, make_rtf_spec,
                                  realizations, sample_splittings, splitting_pdf)
from qed_nlce.ed.operator import SpinHalfOperator

# ------------------------------------------------------------------------------ without qed

SX = np.array([[0, 1], [1, 0]]) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.diag([0.5, -0.5])


def _quad(spec, f):
    from scipy.integrate import quad
    hi = spec["cutoff"] if spec["cutoff"] is not None else np.inf
    return quad(lambda x: f(x) * splitting_pdf(spec, x), 0, hi, limit=400)[0]


@pytest.mark.parametrize("kw", [
    dict(dist="half_lorentzian", width=4.6, cutoff=60.0),
    dict(dist="gaussian", width=2.0, center=3.0),
    dict(dist="gaussian", width=2.0, cutoff=5.0),
    dict(dist="lognormal", width=0.5, center=2.0),
    dict(dist="lognormal", width=0.8, center=2.0, cutoff=4.0),
])
def test_samples_follow_the_density(kw):
    spec = make_rtf_spec(**kw)
    D = sample_splittings(spec, np.random.default_rng(7).random(200_000))
    assert D.min() >= 0 and D.max() <= (spec["cutoff"] or np.inf)
    assert _quad(spec, lambda x: 1.0) == pytest.approx(1.0, abs=1e-8)
    for k in (1, 2):
        m = _quad(spec, lambda x: x ** k)
        assert abs(np.mean(D ** k) - m) < 5 * np.std(D ** k) / np.sqrt(D.size)
    if kw["dist"] == "half_lorentzian":                  # closed form of <Delta^2>
        W, Dm = kw["width"], kw["cutoff"]
        m2 = (2 * W / np.pi) * (Dm - W * math.atan(Dm / W)) / (2 / np.pi * math.atan(Dm / W))
        assert _quad(spec, lambda x: x * x) == pytest.approx(m2, rel=1e-9)


def test_options_are_checked():
    assert make_rtf_spec(None) is None
    assert make_rtf_spec("delta", center=0.0) is None              # Delta = 0: no field
    for bad in (dict(dist="half_lorentzian", width=1.0),          # no cutoff
                dict(dist="half_lorentzian", width=1.0, cutoff=5, center=1.0),
                dict(dist="delta", width=1.0, center=1.0),
                dict(dist="lognormal", width=1.0),
                dict(dist="gaussian", width=0.0),
                dict(dist="gaussian", width=1.0, samples=0),
                dict(dist="gaussian", width=1.0, phase="other")):
        with pytest.raises(ValueError):
            make_rtf_spec(**bad)


def test_streams_are_reproducible_and_independent():
    spec = make_rtf_spec("half_lorentzian", 4.6, cutoff=60.0, samples=50, seed=3)
    a = realizations(cluster_rtf_spec(spec, 2, 5), 7)
    assert a.shape == (50, 7)
    np.testing.assert_array_equal(a, realizations(cluster_rtf_spec(spec, 2, 5), 7))
    assert not np.allclose(a, realizations(cluster_rtf_spec(spec, 2, 6), 7))
    # the same uniforms at another width: the realizations move smoothly
    b = realizations(cluster_rtf_spec(make_rtf_spec("half_lorentzian", 4.7, cutoff=60.0,
                                                    samples=50, seed=3), 2, 5), 7)
    np.testing.assert_allclose(np.angle(a), np.angle(b))
    # delta with a fixed phase: one realization
    d = realizations(cluster_rtf_spec(make_rtf_spec("delta", center=2.0, phase="fixed",
                                                    samples=50), 0, 1), 3)
    np.testing.assert_array_equal(d, np.full((1, 3), 2.0 + 0j))


def test_site_term_is_minus_delta_cos_sin():
    op = SpinHalfOperator(1)
    D, phi = 1.7, 0.6
    add_transverse_field(op, D * np.exp(1j * phi))
    want = -D * (np.cos(phi) * SX + np.sin(phi) * SY)
    # basis convention of SpinHalfOperator: bit 1 = up; order the 2x2 matrix as (up, down)
    H = op.matrix_on_basis(np.array([1, 0]), {1: 0, 0: 1})
    np.testing.assert_allclose(H, want, atol=1e-15)


def test_fixed_phase_restricts_the_merged_sublattice_maps():
    from qed_nlce.hamiltonians.pyrochlore import dedup_plan
    base = dict(Jxx=1.0, Jyy=1.0, Jzz=1.0, h=0.0, field_dir=(1, 1, 1), dipole_octupole=False,
                dJ={}, hQ=0.0)
    assert dedup_plan(base) == dedup_plan({**base, "h_transverse": 1.0}) == ("topology", [])
    pp = {**base, "Jxx": 0.5}                          # J+-+- != 0: bond phases gamma_ij
    m0, p0 = dedup_plan(pp)
    m1, p1 = dedup_plan({**pp, "h_transverse": 1.0})
    assert m0 == m1 == "colored" and set(p1) < set(p0) and (0, 1, 2, 3) in p1


def _fake_expansion(sigma):
    """Site (order 0), bond (order 1, two sites), three-site chain (order 2: two bonds, three
    sites), each with noise sigma on a one-point temperature grid."""
    from qed_nlce.run.NLC_sum import NLCExpansion
    nlc = NLCExpansion(".", ".", 1.0, 1.0, 1)
    nlc.clusters = {0: {"order": 0, "multiplicity": 1.0, "disorder_avg": True},
                    1: {"order": 1, "multiplicity": 1.5, "disorder_avg": True},
                    2: {"order": 2, "multiplicity": 2.0, "disorder_avg": True}}
    nlc.subcluster_info = {0: {"subclusters": {}}, 1: {"subclusters": {0: 2}},
                           2: {"subclusters": {0: 3, 1: 2}}}
    mean = {0: 1.0, 1: 2.5, 2: 4.2}

    def run(rng):
        for c, info in nlc.clusters.items():
            info["thermo_pt"] = {"temperatures": np.array([1.0]),
                                 "energy": np.array([mean[c] + sigma[c] * rng.standard_normal()]),
                                 "specific_heat": np.zeros(1), "entropy": np.zeros(1),
                                 "free_energy": np.zeros(1),
                                 "std_error_energy": np.array([sigma[c]])}
        nlc.calculate_weights()
        return nlc.sum_nlc("direct")
    return nlc, run


def test_disorder_errors_propagate_exactly_through_the_subtraction():
    sigma = {0: 0.3, 1: 0.2, 2: 0.1}
    nlc, run = _fake_expansion(sigma)
    rng = np.random.default_rng(11)
    res = run(rng)
    assert nlc.linear_errors
    # S_0 = P0; S_1 = P0 + 1.5 (P1 - 2 P0); S_2 = S_1 + 2 (P2 - 3 P0 - 2 (P1 - 2 P0))
    a = np.array([[1, 0, 0], [1 - 3, 1.5, 0], [1 - 3 - 6 + 8, 1.5 - 4, 2]])
    s = np.array([sigma[0], sigma[1], sigma[2]])
    want = np.sqrt((a * a) @ (s * s))
    np.testing.assert_allclose(res["energy_partial_stderr"][:, 0], want, rtol=1e-12)
    np.testing.assert_allclose(res["energy_stderr"], want[-1], rtol=1e-12)
    # ... and the Monte Carlo spread of the partial sums over noise replicas agrees
    reps = np.array([run(rng)["energy_partial"][:, 0] for _ in range(4000)])
    np.testing.assert_allclose(reps.std(axis=0), want, rtol=0.05)
    np.testing.assert_allclose(reps.mean(axis=0), a @ np.array([1.0, 2.5, 4.2]), atol=0.05)
    # the weight variance stored per cluster is the exact one as well
    np.testing.assert_allclose(nlc.weight_errs2["energy"][2][0],
                               (3 - 4) ** 2 * 0.09 + 4 * 0.04 + 0.01, rtol=1e-12)


def test_euler_error_is_that_of_the_linear_combination():
    from qed_nlce.core.resummation import euler_sum
    sigma = {0: 0.3, 1: 0.2, 2: 0.1}
    nlc, run = _fake_expansion(sigma)
    nlc.resum_min_order = 0
    nlc.euler_terms = 2
    res = run(np.random.default_rng(1))
    res = nlc.sum_nlc("euler")
    a = np.array([[1, 0, 0], [-2, 1.5, 0], [0, -2.5, 2]], dtype=float)
    e = euler_sum(a, 2)
    s = np.array([0.3, 0.2, 0.1])
    np.testing.assert_allclose(res["energy_stderr"], np.sqrt((e * e) @ (s * s)), rtol=1e-12)


# --------------------------------------------------------------------------------- with qed

def _need_qed():
    pytest.importorskip("qed")
    pytest.importorskip("pynauty")
    pytest.importorskip("h5py")


TGRID = ["--temp_min=0.2", "--temp_max=10000", "--temp_bins=40"]
FULL = dict(Jxx=-0.4, Jyy=-1.0, Jzz=1.3)
ZERO = dict(Jxx=0.0, Jyy=0.0, Jzz=0.0)


def _run(tmp_path, tag, order, J, h, extra=(), cache=False):
    from qed_nlce.cli import main as nlce_main
    base = tmp_path / tag
    argv = ["--geometry=pyrochlore", "--pipeline=full_ed", f"--max_order={order}",
            f"--base_dir={base}", f"--Jxx={J['Jxx']}", f"--Jyy={J['Jyy']}", f"--Jzz={J['Jzz']}",
            f"--h={h}", *TGRID, *extra]
    argv += [f"--cache_dir={tmp_path / 'cache'}"] if cache else ["--no_cache"]
    assert nlce_main(argv) == 0
    return base


def _partial(base, order, prop, stderr=False):
    """(T, partial sums or their standard errors [T, order]) of the run's single point."""
    import qed_nlce
    p = qed_nlce.load(base)[0]
    assert p["orders"][-1] == order
    return p["T"], p[prop]["partial_stderr" if stderr else "partial"].T


def _cluster_files(base, dest):
    """Write the run's stored cluster list (nlce.h5) to ``dest``; returns that folder."""
    import qed_nlce
    from qed_nlce.results import write_cluster_dir
    run = qed_nlce.load(base)
    write_cluster_dir(run.clusters[run[0]["cluster_set"]]["files"].items(), str(dest))
    return dest


def _two_level(eps, hz, T):
    """Cluster totals of one site with levels +-eps/2 (H = -hz S^z - transverse)."""
    x = eps / (2 * T)
    E = -(eps / 2) * np.tanh(x)
    F = -T * np.log(2 * np.cosh(x))
    with np.errstate(invalid="ignore", divide="ignore"):
        Sz = np.where(eps > 0, hz / np.where(eps > 0, eps, 1.0), 0.0) * 0.5 * np.tanh(x)
    return {"energy": E, "specific_heat": x * x / np.cosh(x) ** 2, "free_energy": F,
            "entropy": (E - F) / T, "sz": Sz}


def test_single_site_is_the_two_level_average(tmp_path):
    _need_qed()
    from qed_nlce.hamiltonians import read_cluster_file
    from qed_nlce.hamiltonians.pyrochlore import _Z_LOCAL
    h, W, Dmax, N = 1.7, 1.3, 20.0, 400
    rtf = ["--rtf_dist=half_lorentzian", f"--rtf_width={W}", f"--rtf_cutoff={Dmax}",
           f"--rtf_samples={N}", "--seed=5", "--observables=magnetization"]
    base = _run(tmp_path, "site", 2, ZERO, h, rtf)
    T, _ = _partial(base, 2, "energy")
    spec = make_rtf_spec("half_lorentzian", W, cutoff=Dmax, samples=N, seed=5)
    n = np.ones(3) / np.sqrt(3)
    # (1) order 0 = mean over the realizations actually drawn, cluster by cluster
    want = {k: np.zeros_like(T) for k in ("energy", "specific_heat", "entropy", "free_energy",
                                          "magnetization")}
    files = glob.glob(str(_cluster_files(base, tmp_path / "clusters") / "cluster_*_order_0.dat"))
    assert files
    for path in files:
        cd = read_cluster_file(path)
        c = float(n @ _Z_LOCAL[cd.sublattice[0]])
        t = realizations(cluster_rtf_spec(spec, 0, cd.cluster_id), 1)[:, 0]
        r = _two_level(np.sqrt((h * c) ** 2 + np.abs(t[:, None]) ** 2), h * c, T[None, :])
        for k in ("energy", "specific_heat", "entropy", "free_energy"):
            want[k] += cd.multiplicity * r[k].mean(axis=0)
        want["magnetization"] += cd.multiplicity * c * r["sz"].mean(axis=0)
    for k, v in want.items():
        _, S = _partial(base, 2, k)
        np.testing.assert_allclose(S[:, 0], v, rtol=1e-10, atol=1e-12)
    # (2) every order vs the quadrature over rho(Delta), within 5 propagated standard errors
    for k in ("specific_heat", "entropy", "magnetization"):
        _, S = _partial(base, 2, k)
        _, E = _partial(base, 2, k, stderr=True)
        exact = np.zeros_like(T)
        for c, w in ((1.0, 0.25), (-1 / 3, 0.75)):
            key, fac = ("sz", c) if k == "magnetization" else (k, 1.0)
            for i, t in enumerate(T):
                exact[i] += w * fac * _quad(
                    spec, lambda D: _two_level(np.sqrt((h * c) ** 2 + D * D), h * c, t)[key])
        assert np.all(E > 0)
        assert np.all(np.abs(S - exact[:, None]) < 5 * E + 1e-12), k


def test_zero_splitting_is_the_clean_run(tmp_path):
    _need_qed()
    a = _run(tmp_path, "clean", 2, FULL, 0.8, ["--observables=magnetization"])
    b = _run(tmp_path, "d0", 2, FULL, 0.8, ["--observables=magnetization", "--rtf_dist=delta",
                                            "--rtf_center=0"])
    # a zero splitting is no disorder at all (no realizations drawn), and the numbers are the clean run's
    assert make_rtf_spec("delta", 0.0, center=0.0) is None
    import qed_nlce
    pa, pb = qed_nlce.load(a)[0], qed_nlce.load(b)[0]
    np.testing.assert_array_equal(pa["T"], pb["T"])
    for prop in ("energy", "specific_heat", "entropy", "free_energy", "magnetization"):
        assert sorted(pa[prop]) == sorted(pb[prop]), prop
        for k, v in pa[prop].items():
            if k != "attrs":
                np.testing.assert_array_equal(v, pb[prop][k], err_msg=f"{prop} {k}")


def _cubic16_sites():
    from qed_nlce.prep.pyrochlore_animals import BASIS
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    pos, sub = [], []
    for R in fcc:
        for b in range(4):
            pos.append((R + BASIS[b]) % 1.0)
            sub.append(b)
    pos = np.array(pos)
    bonds = []
    for i, j in itertools.combinations(range(16), 2):
        d = pos[i] - pos[j]
        d -= np.round(d)
        if abs(np.linalg.norm(d) - np.sqrt(2) / 4) < 1e-9:
            bonds.append((i, j))
    assert len(bonds) == 48
    return pos, sub, bonds


def _cubic16_qed(J, h, t):
    """QED_Spin's own builder: non-Kramers exchange + -h_i . S_i with h_i = (Re t_i, Im t_i, h n.z_i)."""
    from qed import input as qi
    from qed_nlce.hamiltonians.pyrochlore import _Z_LOCAL
    pos, sub, bonds = _cubic16_sites()
    lat = qi.lattice.from_neighbor_lists(pos.tolist(), bonds, sublattice=sub)
    b = qi.HamiltonianBuilder(16).pyrochlore_non_kramers(lat, J["Jxx"], J["Jyy"], J["Jzz"])
    n = np.ones(3) / np.sqrt(3)
    b.zeeman_per_site([[float(np.real(t[i])), float(np.imag(t[i])), h * float(n @ _Z_LOCAL[s])]
                       for i, s in enumerate(sub)])
    return b.to_operator()


def test_16_site_builder_matches_qed_spin():
    """H v of the two operators on random vectors of the full 2^16 space (a random field leaves
    no symmetry, so its spectrum would need one 65536 x 65536 complex matrix)."""
    _need_qed()
    from qed_nlce.ed.oftlm import spinhalf_to_qed
    from qed_nlce.hamiltonians.cluster import ClusterData
    from qed_nlce.hamiltonians.pyrochlore import build_pyrochlore_operator
    pos, sub, bonds = _cubic16_sites()
    cd = ClusterData(cluster_id=0, order=0, multiplicity=1.0, n_sites=16)
    cd.sublattice = dict(enumerate(sub))
    cd.edges = list(bonds)
    rng = np.random.default_rng(3)
    for t in (np.full(16, 0.8 + 0j), 1.5 * rng.random(16) * np.exp(2j * np.pi * rng.random(16))):
        mine = spinhalf_to_qed(build_pyrochlore_operator(cd, **FULL, h=0.8, h_transverse=t))
        ref = _cubic16_qed(FULL, 0.8, t)
        for _ in range(3):
            v = rng.standard_normal(1 << 16) + 1j * rng.standard_normal(1 << 16)
            a, b = np.asarray(mine.apply(v)), np.asarray(ref.apply(v))
            assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(b))
        # the transverse term is really there: without it the two differ
        bare = spinhalf_to_qed(build_pyrochlore_operator(cd, **FULL, h=0.8))
        assert np.max(np.abs(np.asarray(bare.apply(v)) - b)) > 1e-3 * np.max(np.abs(b))


def test_uniform_field_agrees_with_16_site_cluster_where_converged(tmp_path):
    _need_qed()
    from qed_nlce.ed.engine import full_spectrum, resolve_cluster_symmetry
    from qed_nlce.run.NLC_sum import spectrum_thermodynamics
    J, D = dict(Jxx=-0.4, Jyy=-0.4, Jzz=1.0), 0.8
    base = _run(tmp_path, "u16", 4, J, 0.0, ["--rtf_dist=delta", f"--rtf_center={D}",
                                             "--rtf_phase=fixed"])
    T, E = _partial(base, 4, "energy")
    _, C = _partial(base, 4, "specific_heat")
    op = _cubic16_qed(J, 0.0, np.full(16, D + 0j))
    ref = spectrum_thermodynamics(full_spectrum(op, resolve_cluster_symmetry(op)), T)
    Eref, Cref = ref["energy"] / 16, ref["specific_heat"] / 16
    sel = (T >= 7.0) & (T <= 200.0)
    assert np.max(np.abs(E[sel, -1] - E[sel, -2]) / np.abs(E[sel, -1])) < 1e-3
    # finite-size error of the periodic cluster ~ (J/T)^2 (see test_nlce_pyrochlore_field.py)
    for X, Xref, tol in ((E[:, -1], Eref, 5e-3), (C[:, -1], Cref, 1.2e-2)):
        rel = np.abs(X / Xref - 1)
        assert np.max(rel[sel]) < tol
        assert np.max(rel[T >= 50.0]) < 3e-4


@pytest.mark.parametrize("dist", ["delta", "half_lorentzian"])
def test_high_T_series_adds_mean_square_splitting(tmp_path, dist):
    _need_qed()
    h = 0.8
    if dist == "delta":
        rtf, m2 = ["--rtf_dist=delta", "--rtf_center=0.9", "--rtf_samples=4"], 0.81
    else:
        rtf = ["--rtf_dist=half_lorentzian", "--rtf_width=0.7", "--rtf_cutoff=5",
               "--rtf_samples=40"]
        m2 = _quad(make_rtf_spec("half_lorentzian", 0.7, cutoff=5.0), lambda x: x * x)
    base = _run(tmp_path, dist, 3, FULL, h, rtf)
    T, C = _partial(base, 3, "specific_heat")
    _, E = _partial(base, 3, "specific_heat", stderr=True)
    Jpm, Jpmpm = -(FULL["Jxx"] + FULL["Jyy"]) / 4, (FULL["Jxx"] - FULL["Jyy"]) / 4
    clean = (h * h / 3 + 12 * (FULL["Jzz"] ** 2 / 16 + Jpm ** 2 / 2 + Jpmpm ** 2 / 2)) / 4
    ct2, err = C[-1] * T[-1] ** 2, E[-1] * T[-1] ** 2
    if dist == "delta":
        np.testing.assert_allclose(ct2[1:], clean + m2 / 4, rtol=2e-4)
        assert ct2[0] == pytest.approx((h * h / 3 + m2) / 4, rel=1e-6)
    else:
        assert np.all(np.abs(ct2[1:] - (clean + m2 / 4)) < 5 * err[1:] + 2e-4 * clean)
        assert abs(ct2[0] - (h * h / 3 + m2) / 4) < 5 * err[0] + 1e-6


def test_fixed_phase_symmetry_merge_is_exact(tmp_path):
    _need_qed()
    rtf = ["--rtf_dist=delta", "--rtf_center=0.7", "--rtf_phase=fixed"]
    a = _run(tmp_path, "merged", 2, FULL, 0.8, rtf)
    b = _run(tmp_path, "unmerged", 2, FULL, 0.8, rtf + ["--no_symmetry_merge"])
    for prop in ("energy", "specific_heat", "entropy", "free_energy"):
        _, Sa = _partial(a, 2, prop)
        _, Sb = _partial(b, 2, prop)
        np.testing.assert_allclose(Sa, Sb, rtol=1e-10, atol=1e-12)


def test_cache_never_replays_another_seed(tmp_path):
    _need_qed()
    rtf = ["--rtf_dist=half_lorentzian", "--rtf_width=1", "--rtf_cutoff=10", "--rtf_samples=5"]
    a = _run(tmp_path, "s1", 1, FULL, 0.8, rtf + ["--seed=1"], cache=True)
    b = _run(tmp_path, "s2", 1, FULL, 0.8, rtf + ["--seed=2"], cache=True)
    c = _run(tmp_path, "s1b", 1, FULL, 0.8, rtf + ["--seed=1"], cache=True)
    _, Sa = _partial(a, 1, "specific_heat")
    _, Sb = _partial(b, 1, "specific_heat")
    _, Sc = _partial(c, 1, "specific_heat")
    assert not np.allclose(Sa, Sb)
    np.testing.assert_array_equal(Sa, Sc)
