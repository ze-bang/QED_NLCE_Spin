"""A device solve that fails is retried on the host (ed/engine.py::_device_or_host).

On an October-2026 QED_Spin 0.7.1 build the little-group GPU lane returned cuSOLVER error 7 for
every block, so with ``--device gpu`` every cluster with a non-abelian point group (every symmetric
zero-field cluster) raised ``qed.errors.ResourceLimit`` and complete-or-abort stopped the run. The
engine now solves such a cluster on the host; the spectrum does not depend on the device. (A later
0.7.1 build solves these blocks on the device, so the retry is a safety net there.)

The first tests simulate the device failure, so they run on any build. The GPU test needs a CUDA
build and a visible GPU (it skips otherwise): the symmetric cluster on real hardware must finish
and match the host, whether or not the device solve fails.
"""
from __future__ import annotations

import itertools
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

qed = pytest.importorskip("qed", reason="qed C++ package not installed")

from qed_nlce.ed import OP_SM, OP_SP, OP_SZ, SpinHalfOperator, spinhalf_to_qed
from qed_nlce.ed.engine import full_spectrum, resolve_cluster_symmetry, thermal_exact

_T = [0.5, 1.0, 2.0, 5.0]


def _xxz(bonds, n, jzz=1.0, jpm=0.15):
    """Zero-field XXZ, H = sum Jzz Sz Sz - Jpm (S+ S- + S- S+), on the given bonds."""
    op = SpinHalfOperator(n)
    for a, b in bonds:
        op.add_two(OP_SZ, a, OP_SZ, b, jzz)
        op.add_two(OP_SP, a, OP_SM, b, -jpm)
        op.add_two(OP_SM, a, OP_SP, b, -jpm)
    return spinhalf_to_qed(op)


def _bowtie():
    """Two corner-sharing tetrahedra (7 sites, point group of order 12): a symmetric zero-field
    cluster of the pyrochlore expansion."""
    bonds = list(itertools.combinations(range(4), 2)) + list(itertools.combinations((3, 4, 5, 6), 2))
    return _xxz(bonds, 7)


def _sz_total(n):
    op = SpinHalfOperator(n)
    for i in range(n):
        op.add_single(OP_SZ, i, 1.0)
    return spinhalf_to_qed(op)


class _FailingDevice:
    """Wraps a qed verb: any device other than "cpu" raises ``exc`` (the cuSOLVER failure as the
    bindings report it); records the devices asked for."""

    def __init__(self, verb, exc):
        self.verb, self.exc, self.devices = verb, exc, []

    def __call__(self, *args, device="cpu", **kw):
        self.devices.append(device)
        if str(device).lower() != "cpu":
            raise self.exc
        return self.verb(*args, device=device, **kw)


def _resource_limit():
    return qed.errors.ResourceLimit(
        "spectrum: the device solve of a dense block of 12 states failed "
        "(little_group_gpu cuSOLVER error 7); device='auto' solves it on the host")


def test_spectrum_retried_on_host_after_device_failure(monkeypatch, caplog):
    qop = _bowtie()
    cs = resolve_cluster_symmetry(qop)
    ref = full_spectrum(qop, cs, device="cpu")
    fake = _FailingDevice(qed.spectrum, _resource_limit())
    monkeypatch.setattr(qed, "spectrum", fake)
    with caplog.at_level(logging.WARNING):
        ev = full_spectrum(qop, cs, device="gpu", log_tag="t")
    assert fake.devices == ["gpu", "cpu"]
    np.testing.assert_array_equal(ev, ref)
    assert ev.shape == (1 << 7,)
    assert any("retrying on the host" in r.getMessage() for r in caplog.records)


def test_thermal_retried_on_host_after_device_failure(monkeypatch, caplog):
    qop = _bowtie()
    cs = resolve_cluster_symmetry(qop)
    obs = [_sz_total(7)]
    ref = thermal_exact(qop, cs, _T, obs, device="cpu")
    fake = _FailingDevice(qed.thermal, _resource_limit())
    monkeypatch.setattr(qed, "thermal", fake)
    with caplog.at_level(logging.WARNING):
        r = thermal_exact(qop, cs, _T, obs, device="gpu", log_tag="t")
    assert fake.devices == ["gpu", "cpu"]
    for key in ("energy", "specific_heat", "entropy", "free_energy", "observables"):
        np.testing.assert_array_equal(r[key], ref[key])
    assert any("retrying on the host" in r.getMessage() for r in caplog.records)


def test_host_failure_is_not_retried(monkeypatch):
    qop = _bowtie()
    cs = resolve_cluster_symmetry(qop)
    calls = []

    def always_fails(*args, device="cpu", **kw):
        calls.append(device)
        raise qed.errors.ResourceLimit("host out of memory")

    monkeypatch.setattr(qed, "spectrum", always_fails)
    with pytest.raises(qed.errors.ResourceLimit):
        full_spectrum(qop, cs, device="cpu")
    assert calls == ["cpu"]


def test_missing_gpu_is_not_hidden(monkeypatch):
    """Only a failed solve falls back: asking for a GPU that is not there still raises."""
    qop = _bowtie()
    cs = resolve_cluster_symmetry(qop)
    fake = _FailingDevice(qed.spectrum, qed.errors.DeviceUnavailable("no CUDA device is visible"))
    monkeypatch.setattr(qed, "spectrum", fake)
    with pytest.raises(qed.errors.DeviceUnavailable):
        full_spectrum(qop, cs, device="gpu")
    assert fake.devices == ["gpu"]


def _gpu_visible() -> bool:
    try:
        return bool(qed.has_cuda_build()) and int(qed._core.cuda_device_count()) > 0
    except (AttributeError, RuntimeError):  # a CPU build, or no driver
        return False


@pytest.mark.skipif(not _gpu_visible(), reason="needs a CUDA build of qed and a visible GPU")
def test_gpu_symmetric_zero_field_cluster_matches_cpu(caplog):
    """A symmetric zero-field cluster with device="gpu" (an October-2026 QED_Spin 0.7.1 build
    raised cuSOLVER error 7 here). It must finish and match the host to roundoff."""
    qop = _bowtie()
    cs = resolve_cluster_symmetry(qop)
    assert cs.num_residues > 1, "the cluster must use the little-group (point-group) lane"
    obs = [_sz_total(7)]
    with caplog.at_level(logging.WARNING):
        ev_gpu = full_spectrum(qop, cs, device="gpu", log_tag="gpu")
        th_gpu = thermal_exact(qop, cs, _T, obs, device="gpu", log_tag="gpu")
    ev_cpu = full_spectrum(qop, cs, device="cpu")
    th_cpu = thermal_exact(qop, cs, _T, obs, device="cpu")
    np.testing.assert_allclose(ev_gpu, ev_cpu, atol=1e-10, rtol=0)
    for key in ("energy", "specific_heat", "entropy", "free_energy", "observables"):
        np.testing.assert_allclose(th_gpu[key], th_cpu[key], atol=1e-10, rtol=1e-10)
    fell_back = [r.getMessage() for r in caplog.records if "retrying on the host" in r.getMessage()]
    print(f"device fallbacks: {len(fell_back)}", *fell_back, sep="\n  ")


def test_fit_forwards_device(monkeypatch, tmp_path):
    """analysis/nlc_fit_triangular.py passes fixed_params["device"] on to the NLCE runner."""
    from qed_nlce.analysis import nlc_fit_triangular as fit

    seen = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd))
        raise subprocess.CalledProcessError(1, cmd, stderr=b"stopped by the test")

    monkeypatch.setattr(fit.subprocess, "run", fake_run)
    base = {"max_order": 2, "temp_bins": 10, "temp_min": 0.5, "temp_max": 10.0,
            "field_dir": [0.0, 0.0, 1.0], "model": "xxz_j1j2"}
    for extra, expect in (({"device": "gpu"}, ["--device", "gpu"]), ({}, None)):
        with pytest.raises(fit.NLCERunError):
            fit.run_nlce_triangular([1.0, 0.0], {**base, **extra}, np.array([1.0, 2.0]),
                                    str(tmp_path))
        cmd = seen[-1]
        if expect is None:
            assert "--device" not in cmd
        else:
            i = cmd.index("--device")
            assert cmd[i:i + 2] == expect
