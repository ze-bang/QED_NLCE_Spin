"""One run, one file: every ``qed-nlce`` run writes exactly ``nlce.h5`` and ``nlce.log``.

Pure tests (no qed): parameter tables, the writer and reader, resumption bookkeeping, the converter of old
text trees. With qed: an order-4 pyrochlore point (field and magnetization) equals the text tables of commit 7c059a3
(tests/data/ref_7c059a3) to 1e-12, and an order-4 triangular point equals them to 1e-12 plus the rounding of the
triangular kernel (see _assert_tri_close); the triangular point does not depend on how many ED workers ran or in
what order they finished; a 10-point run equals 10 single-point runs and enumerates its clusters once; a run
interrupted after 5 points resumes without recomputing them and ends with the same file; a failed point keeps its
temporary folder and names it in nlce.log.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import qed_nlce  # noqa: E402
from qed_nlce import results as R  # noqa: E402
from qed_nlce.core.points import read_table, row_argv  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "ref_7c059a3"
PYRO_REF = ["--geometry=pyrochlore", "--pipeline=full_ed", "--max_order=4", "--Jxx=0.25", "--Jyy=0.25",
            "--Jzz=1", "--h=0.4", "--observables=magnetization", "--thermo", "--temp_min=0.05",
            "--temp_max=50", "--temp_bins=30", "--device=cpu"]
TRI_REF = ["--geometry=triangular_triangle", "--pipeline=full_ed", "--max_order=4", "--J1=1", "--J2=0",
           "--Jz_ratio=0.5", "--thermo", "--temp_min=0.05", "--temp_max=50", "--temp_bins=30", "--device=cpu"]
PYRO_PROPS = ("energy", "specific_heat", "entropy", "free_energy", "magnetization")


def _pyro_parser():
    from qed_nlce.core import get_geometry
    p = argparse.ArgumentParser()
    p.add_argument("--max_order", type=int)
    before = {a.dest for a in p._actions}
    get_geometry("pyrochlore").add_arguments(p)
    return p, {a.dest for a in p._actions if a.dest not in before}


# ------------------------------------------------------------------------------------------- pure tests

def test_parameter_table(tmp_path):
    t = tmp_path / "grid.txt"
    t.write_text("# a grid\n--Jzz  h   field_dir  dipole_octupole\n"
                 "1.0   0.5  1,1,0      1   # trailing comment\n\n-0.5  0    0,0,1      0\n")
    header, rows = read_table(str(t))
    assert header == ["Jzz", "h", "field_dir", "dipole_octupole"] and len(rows) == 2
    p, allowed = _pyro_parser()
    a1 = p.parse_args(row_argv(p, header, rows[0], allowed))
    a2 = p.parse_args(row_argv(p, header, rows[1], allowed))
    assert (a1.Jzz, a1.h, a1.field_dir, a1.dipole_octupole) == (1.0, 0.5, [1.0, 1.0, 0.0], True)
    assert (a2.Jzz, a2.h, a2.field_dir, a2.dipole_octupole) == (-0.5, 0.0, [0.0, 0.0, 1.0], False)
    with pytest.raises(ValueError, match="not a model option"):
        row_argv(p, ["max_order"], ["3"], allowed)
    with pytest.raises(ValueError, match="invalid value"):
        row_argv(p, ["Jzz"], ["abc"], allowed)
    with pytest.raises(ValueError, match="3 comma-joined"):
        row_argv(p, ["field_dir"], ["1,1"], allowed)
    with pytest.raises(ValueError, match="flag"):
        row_argv(p, ["dipole_octupole"], ["maybe"], allowed)
    bad = tmp_path / "bad.txt"
    bad.write_text("Jzz h\n1 2 3\n")
    with pytest.raises(ValueError, match="3 values for 2 columns"):
        read_table(str(bad))
    (tmp_path / "empty.txt").write_text("Jzz\n")
    with pytest.raises(ValueError, match="no points"):
        read_table(str(tmp_path / "empty.txt"))


def test_point_key_ignores_execution_arguments():
    a = {"Jzz": 1.0, "max_order": 4, "num_cores": 8, "base_dir": "x", "cache_dir": "c", "parallel": True}
    b = dict(a, num_cores=32, base_dir="y", cache_dir=None, parallel=False, device="gpu")
    assert R.point_key(a) == R.point_key(b)
    assert R.point_key(a) != R.point_key(dict(a, Jzz=1.0 + 1e-12))
    assert R.point_key(a) != R.point_key(dict(a, max_order=5))


def _data(x):
    T = np.logspace(-1, 1, 5)
    return {"T": T, "orders": np.arange(3),
            "energy": {"partial": np.outer(np.arange(3), T) * x, "value": T * x, "_attrs": {"method": "euler"}}}


def test_writer_and_reader(tmp_path):
    path = str(tmp_path / "nlce.h5")
    rf = R.ResultsFile(path, "geometry", {"geometry": "pyrochlore", "pipeline": "full_ed"})
    s0 = rf.add_cluster_set({"g": 1}, [("cluster_0_order_0.dat", "a\n"), ("subclusters_info.txt", "b\n")])
    assert rf.add_cluster_set({"g": 1}, [("x", "y")]) == s0           # written once
    for i, x in enumerate((1.0, 2.0, 3.0)):
        rf.write_point(f"k{i}", params={"Jzz": x, "field_dir": [1, 1, 1]}, args={"Jzz": x}, data=_data(x),
                       row=i + 1, cluster_set=s0, seconds=0.1)
    assert sorted(rf.finished()) == ["k0", "k1", "k2"]
    run = qed_nlce.load(tmp_path)                                       # the folder works too
    assert len(run) == 3 and run.meta["format"] == R.FORMAT and run.meta["t3_commit"]
    assert run.clusters[s0]["files"]["subclusters_info.txt"] == "b\n"
    assert run.clusters[s0]["signature"] == {"g": 1}
    p = run.find(Jzz=2.0, field_dir=[1, 1, 1])
    assert p["row"] == 2 and p["cluster_set"] == s0 and p["args"] == {"Jzz": 2.0}
    np.testing.assert_array_equal(p["energy"]["value"], _data(2.0)["energy"]["value"])
    assert p["energy"]["attrs"]["method"] == "euler"
    assert run.table("energy").shape == (3, 5)
    with pytest.raises(KeyError):
        run.find(Jzz=5.0)
    # another kind or geometry in the same file is refused
    with pytest.raises(ValueError, match="holds"):
        R.ResultsFile(path, "geometry", {"geometry": "triangular_triangle"})
    with pytest.raises(ValueError, match="holds"):
        R.ResultsFile(path, "spin_model")


def test_unfinished_point_group_is_dropped_on_reopen(tmp_path):
    path = str(tmp_path / "nlce.h5")
    rf = R.ResultsFile(path, "geometry", {"geometry": "pyrochlore"})
    rf.write_point("k0", params={}, args={}, data=_data(1.0))
    with h5py.File(path, "a") as f:                     # a kill in the middle of writing a point
        g = f["points"].create_group("000001")
        g.attrs["key"] = "k1"
    assert len(qed_nlce.load(path)) == 1                # the reader ignores it
    rf2 = R.ResultsFile(path, "geometry", {"geometry": "pyrochlore"})
    assert rf2.finished() == {"k0": "000000"}
    with h5py.File(path, "r") as f:
        assert list(f["points"]) == ["000000"]
    assert rf2.write_point("k1", params={}, args={}, data=_data(2.0)) == "000001"


def test_convert_old_text_trees(tmp_path):
    from qed_nlce.convert import convert
    out = tmp_path / "old.h5"
    n = convert(str(DATA), str(out), log=lambda s: None)
    assert n == {"runs": 2, "written": 2, "skipped": 0, "failed": 0}
    assert convert(str(DATA), str(out), log=lambda s: None)["skipped"] == 2      # rerun: nothing new
    run = qed_nlce.load(out)
    d = DATA / "pyro" / "nlc_results_order_4"
    p = run.find(source="pyro")
    for prop in PYRO_PROPS:
        a = np.loadtxt(d / f"nlc_partial_sums_{prop}.txt")
        np.testing.assert_array_equal(p["T"], a[:, 0])
        np.testing.assert_array_equal(p[prop]["partial"], a[:, 1:].T)
        np.testing.assert_array_equal(p[prop]["value"], np.loadtxt(d / f"nlc_{prop}.txt")[:, 1])
    np.testing.assert_array_equal(p["orders"], [0, 1, 2, 3, 4])
    comp = np.loadtxt(d / "nlc_resummation_comparison.txt")
    np.testing.assert_array_equal(p["energy"]["euler"], comp[:, 1])
    np.testing.assert_array_equal(p["energy"]["wynn"], comp[:, 2])
    assert p["specific_heat"]["attrs"]["trusted_T_min"] == pytest.approx(6.86911898e-01)
    t = run.find(source="tri")
    a = np.loadtxt(DATA / "tri" / "nlc_results_order_4" / "nlc_specific_heat_by_order.txt")
    np.testing.assert_array_equal(t["specific_heat"]["partial"], a[:, 1:].T)


def test_retired_skip_flags_are_refused(tmp_path, capsys):
    from qed_nlce.cli import main as nlce_main
    with pytest.raises(SystemExit) as ei:
        nlce_main([*PYRO_REF[:3], f"--base_dir={tmp_path / 'o'}", "--skip_cluster_gen"])
    assert ei.value.code == 2 and "retired" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_pipeline_may_be_left_out(tmp_path, capsys):
    """--pipeline defaults to full_ed (the documented commands leave it out): without it the parser still reaches
    the full argument set, here the refusal of a retired flag, instead of asking for --pipeline."""
    from qed_nlce.cli import main as nlce_main
    with pytest.raises(SystemExit) as ei:
        nlce_main(["--geometry=pyrochlore", "--max_order=4", f"--base_dir={tmp_path / 'o'}", "--skip_ed"])
    err = capsys.readouterr().err
    assert ei.value.code == 2 and "retired" in err and "arguments are required" not in err
    assert not (tmp_path / "o").exists()


# ------------------------------------------------------------------------------------------- with qed

@pytest.fixture
def qed_env(tmp_path, monkeypatch):
    pytest.importorskip("qed")
    pytest.importorskip("pynauty")
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    monkeypatch.setenv("QED_NLCE_TMPDIR", str(scratch))
    return scratch


def _main(argv):
    from qed_nlce.cli import main as nlce_main
    return nlce_main(list(argv))


def _assert_two_files(out: Path, scratch: Path):
    assert sorted(os.listdir(out)) == ["nlce.h5", "nlce.log"]
    assert os.listdir(scratch) == []                  # the temporary folder is gone


def test_order4_pyrochlore_point_equals_7c059a3(tmp_path, qed_env):
    out = tmp_path / "pyro"
    # as the reference was made: 8 ED workers of one thread each (the same LAPACK path, bit for bit)
    assert _main([*PYRO_REF, f"--base_dir={out}", "--no_cache", "--parallel", "--num_cores=8"]) == 0
    _assert_two_files(out, qed_env)
    run = qed_nlce.load(out)
    assert len(run) == 1 and len(run.clusters) == 1
    p = run[0]
    d = DATA / "pyro" / "nlc_results_order_4"
    comp = np.loadtxt(d / "nlc_resummation_comparison.txt")
    cols = open(d / "nlc_resummation_comparison.txt").read().splitlines()[1].lstrip("#").split()
    for prop in PYRO_PROPS:
        a = np.loadtxt(d / f"nlc_partial_sums_{prop}.txt")
        np.testing.assert_allclose(p["T"], a[:, 0], rtol=1e-15)
        np.testing.assert_allclose(p[prop]["partial"], a[:, 1:].T, rtol=1e-12, atol=1e-12, err_msg=prop)
        np.testing.assert_allclose(p[prop]["value"], np.loadtxt(d / f"nlc_{prop}.txt")[:, 1],
                                   rtol=1e-12, atol=1e-12, err_msg=prop)
        for s in ("euler", "wynn"):
            np.testing.assert_allclose(p[prop][s], comp[:, cols.index(f"{prop}_{s}")],
                                       rtol=1e-12, atol=1e-12, err_msg=f"{prop} {s}")
    assert p["params"]["h"] == 0.4 and p["args"]["max_order"] == 4
    assert p["t3_commit"] == run.meta["t3_commit"]
    assert run.meta["t2"]["qed_version"]
    log = (out / "nlce.log").read_text()
    assert "Step 4: NLCE summation" in log and "cluster generation" in log.lower()


# The triangular kernel (run/NLC_sum_triangular.py, calculate_thermodynamic_quantities) forms E, S and C in one
# pass from the raw, unshifted eigenvalues: C = (<E^2> - <E>^2)/T^2 and S = ln Z + (<E> - E0)/T. Their rounding is
# about eps*|E0|, eps*|E0|/T and eps*E0^2/T^2 per cluster (eps = 2.2e-16, E0 the ground-state energy), added up
# through the NLCE subtraction, and the eigenvalues themselves differ in their last bits between LAPACK builds. So
# two machines agree on E, T*S and T^2*C (the energy variance) to a size that does not grow at low T, but C itself can
# differ well above 1e-12 there: GitHub's runner (OpenBLAS) and the cluster node that made the reference (AOCL)
# differ by up to 3.9e-11 in the order-4 C at T = 0.05-0.08 (2.1e-11 relative, 1.6e-13 in T^2*C). The summation
# order is fixed (test_triangular_point_does_not_depend_on_worker_count), so one machine reproduces itself bit for
# bit. The comparison therefore adds 1e-11 / T^k to the old 1e-12 tolerance, k = 0, 1, 2 for E, S, C: at least 60
# times every difference seen, and still far below any change a wrong cluster, weight or column would make.
TRI_PROPS = {"energy": 0, "entropy": 1, "specific_heat": 2}       # quantity -> k


def _assert_tri_close(actual, desired, T, k, what):
    """|actual - desired| <= 1e-12 (1 + |desired|) + 1e-11 / T^k, entry by entry (see the note above)."""
    actual, desired = np.asarray(actual), np.asarray(desired)
    tol = 1e-12 * (1.0 + np.abs(desired)) + 1e-11 / np.asarray(T) ** k
    diff = np.abs(actual - desired)
    bad = np.argwhere(~(diff <= tol))
    assert bad.size == 0, (f"{what}: {len(bad)} of {diff.size} entries differ beyond the tolerance; worst "
                           f"{float(np.max(diff / tol)):.3g} times it, at {[tuple(int(i) for i in b) for b in bad[:5]]}")


def _assert_tri_equals_reference(p):
    d = DATA / "tri" / "nlc_results_order_4"
    for prop, k in TRI_PROPS.items():
        a = np.loadtxt(d / f"nlc_{prop}_by_order.txt")
        np.testing.assert_allclose(p["T"], a[:, 0], rtol=1e-15)
        _assert_tri_close(p[prop]["partial"], a[:, 1:].T, a[:, 0], k, f"{prop} partial sums")
        _assert_tri_close(p[prop]["value"], np.loadtxt(d / f"nlc_{prop}.txt")[:, 1], a[:, 0], k, f"{prop} value")


def test_order4_triangular_point_equals_7c059a3(tmp_path, qed_env):
    out = tmp_path / "tri"
    assert _main([*TRI_REF, f"--base_dir={out}", "--no_cache", "--parallel", "--num_cores=8"]) == 0
    _assert_two_files(out, qed_env)
    _assert_tri_equals_reference(qed_nlce.load(out)[0])


def test_triangular_point_does_not_depend_on_worker_count(tmp_path, qed_env):
    # 8 and 3 ED workers (one BLAS thread each) finish the clusters in different orders; each cluster's eigenvalues
    # go to its own file and the kernel sums them in a fixed order, so the numbers are identical to the last bit.
    runs = []
    for n in (8, 3):
        out = tmp_path / f"tri{n}"
        assert _main([*TRI_REF, f"--base_dir={out}", "--no_cache", "--parallel", f"--num_cores={n}"]) == 0
        runs.append(qed_nlce.load(out)[0])
    a, b = runs
    np.testing.assert_array_equal(a["T"], b["T"])
    for prop in TRI_PROPS:
        for what in ("partial", "value"):
            np.testing.assert_array_equal(a[prop][what], b[prop][what], err_msg=f"{prop} {what}")


def test_triangular_reference_holds_when_eigenvalues_change_in_their_last_bits(tmp_path, qed_env, monkeypatch):
    # The cross-machine miss reproduced on one machine: each eigenvalue is moved by up to 4 units in its last place,
    # as another LAPACK build may give it, before the kernel uses it. The order-4 C at low T moves by more than the
    # old 1e-12 tolerance (the CI failure of 1ac1620) and stays within the reference comparison's tolerance.
    from qed_nlce.run.NLC_sum_triangular import NLCExpansionTriangular as K
    orig = K.calculate_thermodynamic_quantities
    rng = np.random.default_rng(20261211)

    def last_bits_moved(self, eigenvalues):
        ev = np.asarray(eigenvalues, dtype=float)
        return orig(self, ev * (1.0 + 4 * np.finfo(float).eps * rng.uniform(-1.0, 1.0, ev.shape)))
    monkeypatch.setattr(K, "calculate_thermodynamic_quantities", last_bits_moved)
    out = tmp_path / "tri"
    assert _main([*TRI_REF, f"--base_dir={out}", "--no_cache", "--parallel", "--num_cores=8"]) == 0
    p = qed_nlce.load(out)[0]
    _assert_tri_equals_reference(p)
    a = np.loadtxt(DATA / "tri" / "nlc_results_order_4" / "nlc_specific_heat_by_order.txt")[:, 1:].T
    assert np.max(np.abs(p["specific_heat"]["partial"] - a)) > 1e-12


GRID_BASE = ["--geometry=pyrochlore", "--pipeline=full_ed", "--max_order=2", "--h=0.3",
             "--observables=magnetization", "--temp_min=0.1", "--temp_max=20", "--temp_bins=12", "--no_cache"]
GRID = [(1.0 + 0.1 * i, 0.05 * (i + 1)) for i in range(10)]    # (Jzz, Jxx = Jyy); one cluster set


def _grid_table(tmp_path) -> Path:
    t = tmp_path / "grid.txt"
    t.write_text("Jzz Jxx Jyy\n" + "".join(f"{a!r} {b!r} {b!r}\n" for a, b in GRID))
    return t


def _same_points(fa, fb, n):
    """Points 0..n-1 of two nlce.h5 files hold identical arrays and attributes (timings aside)."""
    skip = {"seconds", "finished"}
    with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b:
        assert sorted(a["points"]) == sorted(b["points"]) == [f"{i:06d}" for i in range(n)]

        def visit(ga, gb):
            assert sorted(ga) == sorted(gb), ga.name
            assert {k for k in ga.attrs if k not in skip} == {k for k in gb.attrs if k not in skip}, ga.name
            for k in ga.attrs:
                if k in skip:
                    continue
                va, vb = ga.attrs[k], gb.attrs[k]
                if k == "args":                       # the same run, written to another folder
                    va, vb = ({x: y for x, y in json.loads(v).items() if x != "base_dir"} for v in (va, vb))
                    assert va == vb, ga.name
                elif isinstance(va, (str, bytes)):
                    assert va == vb, (ga.name, k)
                else:
                    assert np.array_equal(va, vb), (ga.name, k)
            for k in ga:
                if isinstance(ga[k], h5py.Group):
                    visit(ga[k], gb[k])
                else:
                    np.testing.assert_array_equal(ga[k][()], gb[k][()], err_msg=ga[k].name)
        visit(a["points"], b["points"])
        assert sorted(a["clusters"]) == sorted(b["clusters"])
        for k in a["clusters"]:
            assert a["clusters"][k].attrs["signature"] == b["clusters"][k].attrs["signature"]
            assert np.array_equal(a["clusters"][k][()], b["clusters"][k][()])


def _count_generations(monkeypatch):
    from qed_nlce.geometries.pyrochlore import Pyrochlore
    calls = []
    orig = Pyrochlore.generate_clusters

    def counted(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)
    monkeypatch.setattr(Pyrochlore, "generate_clusters", counted)
    return calls


def test_ten_point_run_equals_ten_single_runs(tmp_path, qed_env, monkeypatch):
    calls = _count_generations(monkeypatch)
    out = tmp_path / "grid"
    assert _main([*GRID_BASE, f"--points={_grid_table(tmp_path)}", f"--base_dir={out}"]) == 0
    assert len(calls) == 1                             # clusters enumerated once for the 10 points
    _assert_two_files(out, qed_env)
    run = qed_nlce.load(out)
    assert len(run) == 10 and len(run.clusters) == 1
    for i, (jz, jx) in enumerate(GRID):
        one = tmp_path / f"one{i}"
        assert _main([*GRID_BASE, f"--Jzz={jz!r}", f"--Jxx={jx!r}", f"--Jyy={jx!r}", f"--base_dir={one}"]) == 0
        q = qed_nlce.load(one)[0]
        p = run.find(Jzz=jz, Jxx=jx, Jyy=jx)
        assert p["row"] == i + 1 and p["key"] == q["key"]
        for prop in PYRO_PROPS:
            for what in ("partial", "value", "euler", "wynn"):
                np.testing.assert_allclose(p[prop][what], q[prop][what], rtol=1e-12, atol=1e-12)
    assert len(calls) == 11
    # resubmitting the finished grid computes nothing
    assert _main([*GRID_BASE, f"--points={_grid_table(tmp_path)}", f"--base_dir={out}"]) == 0
    assert len(calls) == 11 and len(qed_nlce.load(out)) == 10
    assert "already in nlce.h5" in (out / "nlce.log").read_text()


def test_interrupted_run_resumes_to_the_same_file(tmp_path, qed_env, monkeypatch):
    table = _grid_table(tmp_path)
    full = tmp_path / "full"
    assert _main([*GRID_BASE, f"--points={table}", f"--base_dir={full}"]) == 0

    from qed_nlce.results import ResultsFile
    orig_write = ResultsFile.write_point
    written = []

    def write_then_stop(self, *a, **k):
        name = orig_write(self, *a, **k)
        written.append(name)
        if len(written) == 5:
            raise KeyboardInterrupt("simulated kill after point 5")
        return name
    monkeypatch.setattr(ResultsFile, "write_point", write_then_stop)
    part = tmp_path / "part"
    with pytest.raises(KeyboardInterrupt):
        _main([*GRID_BASE, f"--points={table}", f"--base_dir={part}"])
    assert len(qed_nlce.load(part)) == 5
    assert sorted(os.listdir(part)) == ["nlce.h5", "nlce.log"] and os.listdir(qed_env) == []
    monkeypatch.setattr(ResultsFile, "write_point", orig_write)

    from qed_nlce.pipelines.full_ed import FullEDPipeline
    summed = []
    orig_sum = FullEDPipeline.summarize

    def counted_sum(self, args, *a, **k):
        summed.append((args.Jzz, args.Jxx))
        return orig_sum(self, args, *a, **k)
    monkeypatch.setattr(FullEDPipeline, "summarize", counted_sum)
    calls = _count_generations(monkeypatch)
    assert _main([*GRID_BASE, f"--points={table}", f"--base_dir={part}"]) == 0
    assert summed == GRID[5:]                          # points 1-5 are not recomputed
    assert calls == []                                 # the cluster list comes back from nlce.h5
    _assert_two_files(part, qed_env)
    _same_points(full / "nlce.h5", part / "nlce.h5", 10)


def test_failed_point_keeps_its_temporary_folder(tmp_path, qed_env, monkeypatch):
    import qed_nlce.core.workflow as wf
    orig = wf.run_ed_in_process

    def fail_second_point(ham_subdir, *a, **k):
        if f"point_{2:06d}" in ham_subdir:
            return False
        return orig(ham_subdir, *a, **k)
    monkeypatch.setattr(wf, "run_ed_in_process", fail_second_point)
    t = tmp_path / "three.txt"
    t.write_text("Jzz\n1.0\n1.5\n2.0\n")
    out = tmp_path / "out"
    assert _main([*GRID_BASE, f"--points={t}", f"--base_dir={out}"]) == 1
    assert sorted(os.listdir(out)) == ["nlce.h5", "nlce.log"]
    run = qed_nlce.load(out)
    assert sorted(p["row"] for p in run) == [1, 3]
    (kept,) = os.listdir(qed_env)
    folder = qed_env / kept / f"point_{2:06d}"
    assert folder.is_dir() and any((folder / "hamiltonians").iterdir())
    assert not (qed_env / kept / f"point_{1:06d}").exists()
    log = (out / "nlce.log").read_text()
    assert "FAILED" in log and str(folder) in log
    # the retry computes only the failed point and cleans up
    monkeypatch.setattr(wf, "run_ed_in_process", orig)
    import shutil
    shutil.rmtree(qed_env / kept)
    assert _main([*GRID_BASE, f"--points={t}", f"--base_dir={out}"]) == 0
    assert sorted(p["row"] for p in qed_nlce.load(out)) == [1, 2, 3]
    _assert_two_files(out, qed_env)
