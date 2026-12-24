"""NLCE of any lattice from a spin_model/1 file (qed_nlce.spinmodel; ``qed-nlce --model``).

Pure tests (spin_model and pynauty, no qed):
* square-lattice site expansion: embeddings per site and topologically distinct clusters per order equal the
  published table (Tang, Khatami, Rigol, Comput. Phys. Commun. 184, 557 (2013), Table 2; knowledge/);
* the up-triangle expansion of the triangular lattice and the tetrahedron expansion of the pyrochlore lattice
  give the clusters of the built-in generators (counts and lattice constants frozen in test_cluster_correctness);
* refusals with the reason: J2 bonds in the triangle expansion (the old geometry's known gap), multi-site terms
  in the bond expansion, spin 1, the explicit form.

With qed (QED_Spin):
* field-only versions of the example models are exact at every order;
* the high-temperature coefficient C T^2 equals the reference reader's exact value Tr(H^2)/(N 2^N);
* the built-in pyrochlore and triangular geometries and ``--model`` give the same partial sums.
"""
from __future__ import annotations

import copy
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import pytest

if os.environ.get("REQUIRE_SPIN_MODEL"):  # set in CI: a missing reader is an error, not a skip
    import spin_model  # noqa: F401
sm = pytest.importorskip("spin_model")
pytest.importorskip("pynauty")

from qed_nlce.spinmodel import LatticeModel, RefusedModel, enumerate_clusters  # noqa: E402
from qed_nlce.spinmodel.examples import (pyrochlore_document, square_heisenberg_document,  # noqa: E402
                                         triangular_document)

# Tang, Khatami, Rigol, CPC 184, 557 (2013), Table 2 (copied in knowledge/square_lattice_site_nlce.md):
# order n -> (linked clusters per site, topologically distinct clusters).
SQUARE_SITE_TABLE2 = {1: (1, 1), 2: (2, 1), 3: (6, 1), 4: (19, 3), 5: (63, 4), 6: (216, 10), 7: (760, 19),
                      8: (2725, 51), 9: (9910, 112), 10: (36446, 300), 11: (135268, 746)}
# frozen in tests/test_cluster_correctness.py (built-in generators)
TRIANGLE_BASED_REFERENCE = {1: (1, Fraction(1)), 2: (1, Fraction(3)), 3: (3, Fraction(11)), 4: (5, Fraction(44)),
                            5: (12, Fraction(186)), 6: (35, Fraction(814))}
PYROCHLORE_EXPECTED_MULTS = {1: [0.5], 2: [1.0], 3: [3.0], 4: [2.0, 9.0], 5: [0.5, 18.0, 27.0]}


def _counts(doc, expansion, order):
    cs = enumerate_clusters(LatticeModel.from_document(doc, expansion), order)
    per = defaultdict(list)
    for c in cs.clusters:
        per[c.order].append(c)
    return cs, per


def test_square_site_expansion_matches_published_table():
    order = 9
    cs, per = _counts(square_heisenberg_document(), "site", order)
    for n in range(1, order + 1):
        emb, topo = SQUARE_SITE_TABLE2[n]
        assert cs.embeddings_per_order[n] == emb, n
        assert sum(c.L for c in per[n]) == pytest.approx(emb), n
        assert len(per[n]) == topo, n


def test_square_site_subclusters_of_the_L_trimer():
    cs, per = _counts(square_heisenberg_document(), "site", 3)
    (site,), (bond,), (tri,) = per[1], per[2], per[3]
    assert (site.L, bond.L, tri.L) == (1.0, 2.0, 6.0)
    assert tri.sub == {site.cid: 3, bond.cid: 2}
    assert bond.sub == {site.cid: 2}


def test_triangle_expansion_equals_builtin_generator():
    cs, per = _counts(triangular_document(J1=1.0, Jz_ratio=0.7, h=0.3), "up", 6)
    assert [c.L for c in per[0]] == [1.0]
    for n, (count, sum_l) in TRIANGLE_BASED_REFERENCE.items():
        assert len(per[n]) == count, n
        assert Fraction(sum(c.count for c in per[n])) == sum_l, n


def test_tetrahedron_expansion_equals_builtin_generator():
    cs, per = _counts(pyrochlore_document(Jxx=0.3, Jyy=0.3, Jzz=1.0), "up,down", 5)
    assert sum(c.L for c in per[0]) == 1.0
    for n, mults in PYROCHLORE_EXPECTED_MULTS.items():
        assert sorted(c.L for c in per[n]) == mults, n
    # each tetrahedron cluster subtracts its sites and its connected sub-tetrahedron sets
    tet = per[1][0]
    assert sorted(tet.sub.values()) == [4] and tet.n_sites == 4 and len(tet.products) == 6 * 3


def test_field_breaks_the_sublattice_merges():
    _, zero = _counts(pyrochlore_document(Jxx=0.3, Jyy=0.3, Jzz=1.0), "up,down", 2)
    _, field = _counts(pyrochlore_document(Jxx=0.3, Jyy=0.3, Jzz=1.0, h=0.5), "up,down", 2)
    assert len(zero[0]) == 1 and len(field[0]) == 2          # [111]: sublattice 0 differs from 1, 2, 3
    assert sum(c.L for c in field[2]) == sum(c.L for c in zero[2]) == 1.0
    assert len(field[2]) > len(zero[2])


def test_triangular_J2_is_refused_by_the_triangle_expansion():
    doc = triangular_document(J1=1.0, J2=0.3)
    with pytest.raises(RefusedModel, match="no 'up' instance") as ei:
        LatticeModel.from_document(doc, "up")
    assert "nnn" in str(ei.value) and "--expansion site" in str(ei.value)
    # the site and bond expansions place every term
    LatticeModel.from_document(doc, "site")
    LatticeModel.from_document(doc, "bond")


def test_multi_site_terms_are_refused_by_the_bond_expansion():
    doc = sm.examples.document("triangular_chirality")
    with pytest.raises(RefusedModel, match="bond expansion cannot place a term on 3 sites"):
        LatticeModel.from_document(doc, "bond")
    LatticeModel.from_document(doc, "up,down")
    m = LatticeModel.from_document(doc, "site")
    assert m.needs_hyper_check


def test_spin_one_and_explicit_form_are_refused():
    with pytest.raises(RefusedModel, match="spin 1/2"):
        LatticeModel.from_document(sm.examples.document("spin1_chain_d"), "site")
    explicit = {"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"exchange": 1.0, "sites": [0, 1]}]}
    with pytest.raises(RefusedModel, match="lattice form"):
        LatticeModel.from_document(explicit, "site")


def test_hyperedge_connectivity_in_the_site_expansion():
    """Ring exchange on a square plaquette with no nearest-neighbour term: two sites of a plaquette are not a
    cluster (no term joins them alone), the full plaquette is."""
    doc = sm.examples.document("square_ring_exchange")
    doc["terms"] = [t for t in doc["terms"] if t["on"] == "sq"]
    cs, per = _counts(doc, "site", 4)
    assert 2 not in per and 3 not in per
    assert sum(c.L for c in per[4]) == 1.0


# ------------------------------------------------------------------------------------------------- with qed
SPIN_HALF_EXAMPLES = ["xxz_chain", "xxz_chain_field", "tfim_chain", "square_j1j2", "triangular_xxz",
                      "honeycomb_khg", "kagome_heisenberg", "pyrochlore_xxz_local", "square_ring_exchange",
                      "triangular_chirality"]


def _field_only(doc, field=(0.3, -0.2, 0.7)):
    """The document with every coupling set to zero (bonds and plaquettes kept) and one field on every site."""
    d = copy.deepcopy(doc)
    terms = []
    for t in d["terms"]:
        t = dict(t)
        for k in ("exchange", "chirality", "single_ion"):
            if k in t:
                t[k] = 0.0
        if "ops" in t:
            t["c"] = 0.0
        if "field" in t:
            continue
        terms.append(t)
    terms.append({"on": "sites", "field": list(field)})
    d["terms"] = terms
    return d


def _exact_ct2(doc) -> float:
    """lim T->inf of C T^2 per site from the reference reader: Tr(H^2)/2^N - (Tr H/2^N)^2 over N, from the unique
    operator-basis expansion of H on a periodic cluster large enough for every term (no image of any term)."""
    dim = len(doc["lattice"]["vectors"])
    L = 6 if dim < 3 else 3
    m = sm.load(doc, cluster={"L": [L] * dim, "bc": "periodic"})
    X = sm.checks.expansion(m)
    var = 0.0
    for key, c in X.items():
        if key == ():
            continue
        w = 1.0
        for _, lab in key:
            w *= 1.0 if lab[0] == "D" else 0.5      # spin 1/2: tr(D^2)/2 = 1, tr(E^dag E)/2 = 1/2
        var += abs(c) ** 2 * w
    return var / m.N


def _nlce(doc, expansion, order, T):
    qed = pytest.importorskip("qed")  # noqa: F841
    from qed_nlce.spinmodel import run
    return run(doc, expansion, order, T, log=lambda s: None)


@pytest.mark.parametrize("name", SPIN_HALF_EXAMPLES)
def test_field_only_examples_are_exact_at_every_order(name):
    pytest.importorskip("qed")
    doc = _field_only(sm.examples.document(name))
    T = np.logspace(-1, 2, 7)
    hn = float(np.linalg.norm([0.3, -0.2, 0.7]))
    x = hn / T
    Cex = x ** 2 * np.exp(x) / (1 + np.exp(x)) ** 2
    Fex = -T * np.log(2 * np.cosh(x / 2))
    Sex = np.log(2 * np.cosh(x / 2)) - (x / 2) * np.tanh(x / 2)
    for exp, order in (("site", 3), ("bond", 2)):
        res = _nlce(doc, exp, order, T)
        for p, ex in (("specific_heat", Cex), ("entropy", Sex), ("free_energy", Fex)):
            S = np.asarray(res["partial_sums"][p])
            np.testing.assert_allclose(S, np.repeat(ex[None, :], S.shape[0], 0), rtol=1e-11, atol=1e-11,
                                       err_msg=f"{exp} {p}")


@pytest.mark.parametrize("name", SPIN_HALF_EXAMPLES)
def test_high_T_coefficient_equals_the_reference_reader(name):
    pytest.importorskip("qed")
    doc = sm.examples.document(name)
    ct2 = _exact_ct2(doc)
    T = np.array([1e5, 1e6])
    order = 4 if name in ("square_ring_exchange",) else 3
    res = _nlce(doc, "site", order, T)
    C = np.asarray(res["partial_sums"]["specific_heat"])
    assert C[-1, -1] * T[-1] ** 2 == pytest.approx(ct2, rel=1e-5)
    S = np.asarray(res["partial_sums"]["entropy"])
    assert S[-1, -1] == pytest.approx(np.log(2), abs=1e-6)


def test_plaquette_expansions_high_T():
    pytest.importorskip("qed")
    T = np.array([1e5, 1e6])
    for doc, exp in ((sm.examples.document("triangular_chirality"), "up,down"),
                     (sm.examples.document("square_ring_exchange"), "sq"),
                     (pyrochlore_document(Jxx=-0.4, Jyy=-1.0, Jzz=1.3, h=0.8), "up,down")):
        res = _nlce(doc, exp, 2, T)
        C = np.asarray(res["partial_sums"]["specific_heat"])
        assert C[-1, -1] * T[-1] ** 2 == pytest.approx(_exact_ct2(doc), rel=1e-5), exp


def test_energy_constants_count_once():
    """A constant c in the file (per unit cell) shifts E and F by c per basis site at every order and leaves C and S
    alone; a constant in a cluster document is part of its operator (``qed.from_spin_model``), so its spectrum moves
    by c, once."""
    qed = pytest.importorskip("qed")
    from qed_nlce.ed import engine
    from qed_nlce.spinmodel import cluster_document
    T = np.array([0.3, 1.0, 5.0])
    doc = sm.examples.document("honeycomb_khg")
    res = {c: _nlce(dict(doc, constant=c), "site", 3, T)["partial_sums"] for c in (0.0, 0.7)}
    nb = len(doc["lattice"]["basis"])
    for p, shift in (("energy", 0.7 / nb), ("free_energy", 0.7 / nb), ("entropy", 0.0), ("specific_heat", 0.0)):
        np.testing.assert_allclose(np.asarray(res[0.7][p]) - np.asarray(res[0.0][p]), shift, atol=1e-13, err_msg=p)

    pair = cluster_document(2, [(1.0 + 0j, (("Sz", 0), ("Sz", 1)))])
    for c in (0.0, 0.7):
        H = qed.from_spin_model(dict(pair, constant=c)).H
        E = engine.full_spectrum(H, engine.resolve_cluster_symmetry(H))
        np.testing.assert_allclose(np.sort(E), np.array([-0.25, -0.25, 0.25, 0.25]) + c, atol=1e-14)


def _builtin_partial_sums(tmp_path, tag, argv, order, triangular=False):
    from qed_nlce.cli import main as nlce_main
    base = tmp_path / tag
    assert nlce_main([*argv, "--pipeline=full_ed", f"--max_order={order}", f"--base_dir={base}", "--no_cache",
                      "--temp_min=0.05", "--temp_max=50", "--temp_bins=30"]) == 0
    import qed_nlce
    pt = qed_nlce.load(base)[0]
    return pt["T"], {p: pt[p]["partial"] for p in ("energy", "specific_heat", "entropy")}


ENERGY_SCALE = {"energy": 0, "free_energy": 0, "entropy": 1, "specific_heat": 2}   # power of T


def _assert_same(T, old, res, energy_atol=None):
    """Partial sums equal to 1e-12 (relative to max(1, |value|)).

    ``energy_atol``: the triangular kernel works from the raw (unshifted) eigenvalues: C = (<E^2> - <E>^2) / T^2 and
    S = ln Z + (<E> - E0) / T, so its variance C T^2 and its T S = <E> - F carry absolute rounding errors ~ eps
    <E^2> and eps |E0| per cluster, amplified by the subtraction (this path and the pyrochlore kernel take the
    variance about the mean and the Boltzmann sums from the ground state). Its E, T S and C T^2 are then compared
    with absolute tolerance ``energy_atol`` (energy units) besides rtol 1e-12."""
    np.testing.assert_allclose(np.asarray(res["T"]), T, rtol=1e-14)
    for p, S_old in old.items():
        S_new = np.asarray(res["partial_sums"][p])
        assert S_new.shape == S_old.shape, p
        if energy_atol is not None:
            w = T ** ENERGY_SCALE[p]
            np.testing.assert_allclose(S_new * w, S_old * w, rtol=1e-12, atol=energy_atol, err_msg=p)
        else:
            np.testing.assert_allclose(S_new, S_old, rtol=1e-12, atol=1e-12, err_msg=p)


def test_same_numbers_as_the_pyrochlore_geometry(tmp_path):
    pytest.importorskip("qed")
    J = dict(Jxx=-0.4, Jyy=-1.0, Jzz=1.3)
    h = 0.8
    T, old = _builtin_partial_sums(tmp_path, "pyro", ["--geometry=pyrochlore", f"--Jxx={J['Jxx']}",
                                                      f"--Jyy={J['Jyy']}", f"--Jzz={J['Jzz']}", f"--h={h}"], 3)
    res = _nlce(pyrochlore_document(h=h, **J), "up,down", 3, T)
    _assert_same(T, old, res)


def test_same_numbers_as_the_triangular_geometry(tmp_path):
    pytest.importorskip("qed")
    T, old = _builtin_partial_sums(tmp_path, "tri", ["--geometry=triangular_triangle", "--model=xxz_j1j2",
                                                     "--J1=1.0", "--Jz_ratio=0.7", "--h=0.3"], 4, triangular=True)
    res = _nlce(triangular_document(J1=1.0, Jz_ratio=0.7, h=0.3), "up", 4, T)
    _assert_same(T, old, res, energy_atol=1e-11)


def test_cli_writes_nlce_h5_and_refuses_with_status_2(tmp_path):
    pytest.importorskip("qed")
    import qed_nlce
    from qed_nlce.cli import main as nlce_main
    f = tmp_path / "tri.json"
    f.write_text(json.dumps(triangular_document(J1=1.0, J2=0.3)))
    assert nlce_main(["--model", str(f), "--expansion", "up", "--max_order", "2",
                      f"--base_dir={tmp_path / 'r'}"]) == 2
    assert not (tmp_path / "r" / "nlce.h5").exists()
    assert nlce_main(["--model", str(f), "--expansion", "site", "--max_order", "3", f"--base_dir={tmp_path / 's'}",
                      "--temp_bins=5"]) == 0
    assert sorted(os.listdir(tmp_path / "s")) == ["nlce.h5", "nlce.log"]
    run = qed_nlce.load(tmp_path / "s")
    (p,) = run.points
    info = json.loads(p["attrs"]["run_info"])
    assert list(p["orders"]) == [1, 2, 3] and len(p["T"]) == 5
    assert info["model"]["document_sha256"] and info["t3_commit"] and p["t3_commit"]
    assert p["specific_heat"]["partial"].shape == (3, 5) and p["params"]["expansion"] == "site"
    clusters = json.loads(run.clusters[p["cluster_set"]]["files"]["clusters.json"])
    assert clusters and all("n_sites" in c for c in clusters)
    # the same command again finds its point and computes nothing
    assert nlce_main(["--model", str(f), "--expansion", "site", "--max_order", "3", f"--base_dir={tmp_path / 's'}",
                      "--temp_bins=5"]) == 0
    assert len(qed_nlce.load(tmp_path / "s")) == 1
    assert "already in" in (tmp_path / "s" / "nlce.log").read_text()
