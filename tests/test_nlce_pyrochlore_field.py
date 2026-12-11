"""End-to-end pyrochlore NLCE in a [111] field (real workflow: generation, Hamiltonians, qed ED,
summation). Needs the qed engine.

* field only: every order from 0 on is EXACT at every temperature (C, S, E, F and M);
* full non-Kramers model: C T^2 -> [h^2/3 + 12 (Jzz^2/16 + Jpm^2/2 + Jpmpm^2/2)] / 4 per site;
* the magnetization observable equals -dF/dh, a bond-class observable equals dF/dJ;
* zero field: partial sums from order 2 on are identical with and without the order-0 sites;
* agreement with exact diagonalization of the 16-site periodic cubic cluster built with
  QED_Spin's own non-Kramers builder, where the expansion has converged.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

qed = pytest.importorskip("qed")
pytest.importorskip("pynauty")
pytest.importorskip("h5py")

from qed_nlce.cli import main as nlce_main  # noqa: E402

TGRID = ["--temp_min=0.2", "--temp_max=10000", "--temp_bins=40"]
FULL = dict(Jxx=-0.4, Jyy=-1.0, Jzz=1.3)


def _run(tmp_path, tag, order, J, h, extra=()):
    base = tmp_path / tag
    argv = ["--geometry=pyrochlore", "--pipeline=full_ed", f"--max_order={order}",
            f"--base_dir={base}", "--no_cache", f"--Jxx={J['Jxx']}", f"--Jyy={J['Jyy']}",
            f"--Jzz={J['Jzz']}", f"--h={h}", *TGRID, *extra]
    assert nlce_main(argv) == 0
    assert sorted(os.listdir(base)) == ["nlce.h5", "nlce.log"]
    return base


def _partial(d, prop):
    """(T, partial sums [T, order]) of the run's single point."""
    import qed_nlce
    p = qed_nlce.load(d)[0]
    return p["T"], p[prop]["partial"].T


def _schottky(x):
    return x ** 2 * np.exp(x) / (1 + np.exp(x)) ** 2


@pytest.mark.parametrize("observables", [False, True])
def test_field_only_is_exact_at_every_order(tmp_path, observables):
    h = 1.7
    extra = ["--observables=magnetization"] if observables else []
    d = _run(tmp_path, "f", 3, dict(Jxx=0.0, Jyy=0.0, Jzz=0.0), h, extra)
    T, C = _partial(d, "specific_heat")
    _, S = _partial(d, "entropy")
    _, F = _partial(d, "free_energy")
    w = np.array([1.0, 1 / 3, 1 / 3, 1 / 3])           # |n.z_b| for [111]
    Cex = np.mean([_schottky(h * c / T) for c in w], axis=0)
    Fex = -T * np.mean([np.log(2 * np.cosh(h * c / (2 * T))) for c in w], axis=0)
    Sex = np.mean([np.log(2 * np.cosh(h * c / (2 * T))) - (h * c / (2 * T)) * np.tanh(h * c / (2 * T))
                   for c in w], axis=0)
    tol = 1e-8 if observables else 1e-11
    assert C.shape[1] == 4                               # orders 0..3
    np.testing.assert_allclose(C, np.repeat(Cex[:, None], 4, 1), atol=tol)
    np.testing.assert_allclose(S, np.repeat(Sex[:, None], 4, 1), atol=tol)
    np.testing.assert_allclose(F, np.repeat(Fex[:, None], 4, 1), atol=tol * 10)
    assert S[-1, 0] == pytest.approx(np.log(2), abs=1e-7)
    assert C[-1, -1] * T[-1] ** 2 == pytest.approx(h * h / 12, rel=1e-6)
    if observables:
        _, M = _partial(d, "magnetization")
        Mex = np.mean([c * 0.5 * np.tanh(h * c / (2 * T)) for c in w], axis=0)
        np.testing.assert_allclose(M, np.repeat(Mex[:, None], 4, 1), atol=tol)


def test_full_model_high_T_series(tmp_path):
    h = 0.8
    d = _run(tmp_path, "full", 3, FULL, h)
    T, C = _partial(d, "specific_heat")
    Jpm, Jpmpm = -(FULL["Jxx"] + FULL["Jyy"]) / 4, (FULL["Jxx"] - FULL["Jyy"]) / 4
    ct2 = (h * h / 3 + 12 * (FULL["Jzz"] ** 2 / 16 + Jpm ** 2 / 2 + Jpmpm ** 2 / 2)) / 4
    np.testing.assert_allclose(C[-1, 1:] * T[-1] ** 2, ct2, rtol=2e-4)   # O(J/T) at T = 1e4
    assert C[-1, 0] * T[-1] ** 2 == pytest.approx(h * h / 12, rel=1e-6)  # order 0: sites only


def test_magnetization_equals_minus_dF_dh(tmp_path):
    # Compared for T <= 20: at higher T the free energy (~ -T ln 2 per site) is so large that the
    # central difference of two summed F's loses the digits M carries (M ~ h/12T).
    h, dh = 0.8, 1e-4
    dM = _run(tmp_path, "m", 2, FULL, h, ["--observables=magnetization,zz_apex"])
    T, M = _partial(dM, "magnetization")
    sel = T <= 20.0
    _, Fp = _partial(_run(tmp_path, "p", 2, FULL, h + dh), "free_energy")
    _, Fm = _partial(_run(tmp_path, "mm", 2, FULL, h - dh), "free_energy")
    np.testing.assert_allclose(M[sel], -(Fp - Fm)[sel] / (2 * dh), rtol=1e-6, atol=1e-8)
    # high T: Curie law M -> h/(12 T) per site
    assert M[-1, -1] == pytest.approx(h / (12 * T[-1]), rel=1e-3)
    # dF/dJzz_apex = <sum over apex bonds S^z S^z> (per site)
    _, Z = _partial(dM, "zz_apex")
    dJ = 1e-4
    _, Gp = _partial(_run(tmp_path, "jp", 2, FULL, h, [f"--dJ_zz_apex={dJ}"]), "free_energy")
    _, Gm = _partial(_run(tmp_path, "jm", 2, FULL, h, [f"--dJ_zz_apex={-dJ}"]), "free_energy")
    np.testing.assert_allclose(Z[sel], (Gp - Gm)[sel] / (2 * dJ), rtol=1e-6, atol=1e-8)


def test_zero_field_partial_sums_unchanged_from_order_2(tmp_path):
    J = dict(Jxx=-0.4, Jyy=-0.4, Jzz=1.0)
    a = _run(tmp_path, "site", 4, J, 0.0)
    b = _run(tmp_path, "nosite", 4, J, 0.0, ["--no_site_clusters"])
    for prop in ("energy", "specific_heat", "entropy"):
        _, Sa = _partial(a, prop)        # orders 0..4
        _, Sb = _partial(b, prop)        # orders 1..4
        np.testing.assert_allclose(Sa[:, 2:], Sb[:, 1:], rtol=1e-10, atol=1e-12)
    _, Sa = _partial(a, "entropy")
    _, Sb = _partial(b, "entropy")
    np.testing.assert_allclose(Sb[-1, 0], 2 * np.log(2), rtol=1e-6)   # legacy order 1 double counts
    np.testing.assert_allclose(Sa[-1, 1], np.log(2), rtol=1e-6)


def _cubic16(J, h):
    """16-site periodic cubic pyrochlore cluster, Hamiltonian from QED_Spin's own builder."""
    from qed import input as qi
    from qed_nlce.hamiltonians.pyrochlore import _Z_LOCAL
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
    lat = qi.lattice.from_neighbor_lists(pos.tolist(), bonds, sublattice=sub)
    b = qi.HamiltonianBuilder(16).pyrochlore_non_kramers(lat, J["Jxx"], J["Jyy"], J["Jzz"])
    n = np.ones(3) / np.sqrt(3)
    b.zeeman_per_site([[0.0, 0.0, h * float(n @ _Z_LOCAL[s])] for s in sub])
    return b.to_operator()


def test_agrees_with_16_site_periodic_cluster_where_converged(tmp_path):
    from qed_nlce.ed.engine import full_spectrum, resolve_cluster_symmetry
    from qed_nlce.run.NLC_sum import spectrum_thermodynamics
    h = 0.8
    d = _run(tmp_path, "cmp", 4, FULL, h)
    T, E = _partial(d, "energy")
    _, C = _partial(d, "specific_heat")
    op = _cubic16(FULL, h)
    ev = full_spectrum(op, resolve_cluster_symmetry(op))
    ref = spectrum_thermodynamics(ev, T)
    Eref, Cref = ref["energy"] / 16, ref["specific_heat"] / 16
    sel = (T >= 7.0) & (T <= 200.0)
    # The NLCE has converged there (last two orders agree) ...
    assert np.max(np.abs(E[sel, -1] - E[sel, -2]) / np.abs(E[sel, -1])) < 1e-3
    # ... while the periodic 16-site cluster carries a finite-size error: its 4-bond loops
    # through the boundary enter ln Z at order beta^4, i.e. a relative error ~ (J/T)^2 in E and C
    # (measured on this grid: E 2.9e-3 and C 8.1e-3 at T = 7.2, both falling ~1.6x per grid step,
    # i.e. ~T^-2). A wrong bond set, field normalisation or coupling convention would instead
    # differ at O(J/T).
    for X, Xref, tol in ((E[:, -1], Eref, 5e-3), (C[:, -1], Cref, 1.2e-2)):
        rel = np.abs(X / Xref - 1)
        assert np.max(rel[sel]) < tol
        assert np.max(rel[T >= 50.0]) < 3e-4
