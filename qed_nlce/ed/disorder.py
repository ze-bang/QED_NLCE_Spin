"""Quenched random transverse field, disorder-averaged cluster by cluster.

Every site of a cluster carries the term

    - Delta_i (cos phi_i S^x_i + sin phi_i S^y_i) = - (t_i^* S^+_i + t_i S^-_i) / 2,
      t_i = Delta_i exp(i phi_i),

with ``Delta_i >= 0`` drawn independently on every site from one distribution and ``phi_i``
either uniform on [0, 2 pi) (``phase="random"``) or 0 (``phase="fixed"``: a pure S^x term).
``Delta`` is the full splitting of the site doublet (the coefficient of S^x, not of sigma^x).
For a non-Kramers doublet this is the random-strain splitting of e.g. Benton, PRL 121, 037203
(2018).

Distributions (all renormalised on [0, cutoff]; ``cutoff`` is infinite unless given):

* ``half_lorentzian``  rho(D) = 2W / [pi (D^2 + W^2)], D >= 0 (needs a finite cutoff: its mean
  diverges, and with it the averaged energy and free energy);
* ``gaussian``         rho(D) ~ exp(-(D - c)^2 / 2W^2), D >= 0, centre c >= 0;
* ``lognormal``        ln D ~ Normal(ln c, W^2): median c > 0, W the standard deviation of ln D;
* ``delta``            D = c on every site (W must be 0).

Samples come from the inverse cumulative distribution of one uniform stream, so the same seed
gives the same uniforms at every parameter point (field, couplings, width): curves computed at
different points share their realizations, and their differences are smooth.

The disorder average of a cluster's extensive thermodynamics (E, C, S, F) and observables is the
mean over ``samples`` independent realizations, each solved exactly by qed; its standard error
(sample standard deviation / sqrt(samples)) is stored beside it. The NLCE subtraction then acts
on the averages, which is exact in the limit of many samples because the disorder is independent
from site to site. Different clusters use independent streams (seeded by the base seed, the
cluster's order and its id).
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Optional, Sequence

import numpy as np

from .operator import OP_SM, OP_SP, SpinHalfOperator

__all__ = [
    "RTF_DISTS",
    "RTF_PHASES",
    "SPEC_FILE",
    "make_rtf_spec",
    "cluster_rtf_spec",
    "is_deterministic",
    "sample_splittings",
    "splitting_pdf",
    "realizations",
    "add_transverse_field",
    "write_disorder_spec",
    "read_disorder_spec",
    "disorder_average",
]

RTF_DISTS = ("half_lorentzian", "gaussian", "lognormal", "delta")
RTF_PHASES = ("random", "fixed")
#: Per-cluster disorder description, written next to Trans.dat / InterAll.dat (so it is part of
#: the content hash of the eigenvalue cache key).
SPEC_FILE = "disorder.json"
_SPEC_VERSION = 1


def make_rtf_spec(dist: Optional[str], width: float = 0.0, center: float = 0.0,
                  cutoff: float = math.inf, phase: str = "random", samples: int = 100,
                  seed: int = 1) -> Optional[dict]:
    """Validated random-transverse-field description, or None when there is no field
    (``dist`` None, or ``delta`` with ``center`` 0: Delta = 0 on every site)."""
    if dist is None:
        return None
    if dist not in RTF_DISTS:
        raise ValueError(f"rtf_dist must be one of {RTF_DISTS}, got {dist!r}")
    if phase not in RTF_PHASES:
        raise ValueError(f"rtf_phase must be one of {RTF_PHASES}, got {phase!r}")
    width, center, cutoff = float(width), float(center), float(cutoff)
    if not (cutoff > 0):
        raise ValueError(f"rtf_cutoff must be > 0, got {cutoff}")
    if int(samples) < 1:
        raise ValueError(f"rtf_samples must be >= 1, got {samples}")
    if int(seed) < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if dist == "delta":
        if width != 0.0:
            raise ValueError("rtf_dist delta takes its splitting from --rtf_center; rtf_width must be 0")
        if center < 0 or center > cutoff:
            raise ValueError("rtf_dist delta needs 0 <= rtf_center <= rtf_cutoff")
        if center == 0.0:
            return None
    else:
        if not (width > 0 and math.isfinite(width)):
            raise ValueError(f"rtf_dist {dist} needs a finite rtf_width > 0, got {width}")
        if dist == "half_lorentzian":
            if center != 0.0:
                raise ValueError("rtf_dist half_lorentzian has no centre (rtf_center must be 0)")
            if not math.isfinite(cutoff):
                raise ValueError("rtf_dist half_lorentzian needs a finite --rtf_cutoff: its mean "
                                 "diverges, and so would the averaged energy and free energy")
        elif dist == "gaussian" and center < 0:
            raise ValueError("rtf_dist gaussian needs rtf_center >= 0")
        elif dist == "lognormal" and not center > 0:
            raise ValueError("rtf_dist lognormal needs rtf_center (the median) > 0")
    return {
        "kind": "random_transverse_field", "version": _SPEC_VERSION, "dist": dist,
        "width": width, "center": center,
        "cutoff": cutoff if math.isfinite(cutoff) else None,
        "phase": phase, "samples": int(samples), "seed": int(seed),
    }


def cluster_rtf_spec(spec: dict, order: int, cluster_id: int) -> dict:
    """``spec`` with the random stream of one cluster (independent across clusters)."""
    out = dict(spec)
    out["stream"] = [int(spec["seed"]), int(order), int(cluster_id)]
    return out


def is_deterministic(spec: dict) -> bool:
    """One realization only: the same Delta and phase on every site."""
    return spec["dist"] == "delta" and spec["phase"] == "fixed"


def _cut(spec: dict) -> float:
    return math.inf if spec.get("cutoff") is None else float(spec["cutoff"])


def sample_splittings(spec: dict, u) -> np.ndarray:
    """Inverse cumulative distribution: uniforms ``u`` in [0, 1) -> splittings Delta >= 0."""
    from scipy.special import ndtr, ndtri
    u = np.asarray(u, dtype=float)
    dist, W, c, D = spec["dist"], float(spec["width"]), float(spec["center"]), _cut(spec)
    if dist == "delta":
        return np.full(u.shape, c)
    if dist == "half_lorentzian":
        return W * np.tan(u * math.atan(D / W))
    if dist == "gaussian":
        a, b = float(ndtr(-c / W)), float(ndtr((D - c) / W))
        return np.clip(c + W * ndtri(a + u * (b - a)), 0.0, D)
    if dist == "lognormal":
        b = float(ndtr((math.log(D) - math.log(c)) / W)) if math.isfinite(D) else 1.0
        with np.errstate(divide="ignore"):
            return np.clip(c * np.exp(W * ndtri(u * b)), 0.0, D)
    raise ValueError(f"unknown rtf_dist {dist!r}")


def splitting_pdf(spec: dict, x) -> np.ndarray:
    """Probability density rho(Delta) of the (truncated, renormalised) distribution."""
    from scipy.special import ndtr
    x = np.asarray(x, dtype=float)
    dist, W, c, D = spec["dist"], float(spec["width"]), float(spec["center"]), _cut(spec)
    inside = (x >= 0) & (x <= D)
    if dist == "half_lorentzian":
        rho = 2 * W / (math.pi * (x * x + W * W)) / (2 / math.pi * math.atan(D / W))
    elif dist == "gaussian":
        norm = float(ndtr((D - c) / W) - ndtr(-c / W))
        rho = np.exp(-0.5 * ((x - c) / W) ** 2) / (W * math.sqrt(2 * math.pi)) / norm
    elif dist == "lognormal":
        norm = float(ndtr((math.log(D) - math.log(c)) / W)) if math.isfinite(D) else 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(x > 0, np.exp(-0.5 * ((np.log(np.where(x > 0, x, 1.0)) - math.log(c)) / W) ** 2)
                           / (np.where(x > 0, x, 1.0) * W * math.sqrt(2 * math.pi)), 0.0) / norm
    else:
        raise ValueError(f"rtf_dist {dist!r} has no density")
    return np.where(inside, rho, 0.0)


def realizations(spec: dict, n_sites: int) -> np.ndarray:
    """(samples, n_sites) complex t_i = Delta_i exp(i phi_i) for one cluster's stream."""
    stream = spec.get("stream", [spec["seed"]])
    rng = np.random.default_rng(np.random.SeedSequence([int(s) for s in stream]))
    n = 1 if is_deterministic(spec) else int(spec["samples"])
    delta = sample_splittings(spec, rng.random((n, int(n_sites))))
    if spec["phase"] == "random":
        return delta * np.exp(2j * np.pi * rng.random((n, int(n_sites))))
    return delta.astype(complex)


def add_transverse_field(op: SpinHalfOperator, t) -> SpinHalfOperator:
    """Add -(t_i^* S^+_i + t_i S^-_i)/2 = -Delta_i (cos phi_i S^x_i + sin phi_i S^y_i) on every
    site (``t`` a scalar for every site, or one complex number per site). Returns ``op``."""
    tt = np.broadcast_to(np.asarray(t, dtype=complex), (op.num_sites,))
    for i, ti in enumerate(tt):
        if ti != 0:
            op.add_single(OP_SP, i, -np.conj(ti) / 2)
            op.add_single(OP_SM, i, -ti / 2)
    return op


def write_disorder_spec(ham_subdir: str, spec: Optional[dict]) -> None:
    """Write ``spec`` to ``<ham_subdir>/disorder.json``; with None remove a stale one."""
    path = os.path.join(ham_subdir, SPEC_FILE)
    if spec is None:
        if os.path.exists(path):
            os.remove(path)
        return
    os.makedirs(ham_subdir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(spec, f, sort_keys=True, indent=1)
        f.write("\n")


def read_disorder_spec(ham_subdir: str) -> Optional[dict]:
    path = os.path.join(ham_subdir, SPEC_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        spec = json.load(f)
    if spec.get("kind") != "random_transverse_field" or int(spec.get("version", 0)) != _SPEC_VERSION:
        raise ValueError(f"{path}: unknown disorder description {spec.get('kind')!r} "
                         f"version {spec.get('version')!r}")
    return spec


def _no_spatial_symmetry(qop):
    """ClusterSymmetry of a realization with independent random site terms: no spatial
    symmetry (skips the graph-automorphism search for every sample); qed still applies the
    S^z / spin-flip / time-reversal toggles it detects."""
    from qed import _core
    from .engine import ClusterSymmetry, _is_real
    content = _core.sectors.sz_content(qop)
    return ClusterSymmetry(spatial=None, sz_conserved=content == _core.sectors.SzContent.U1,
                           sz_parity=content == _core.sectors.SzContent.Parity,
                           real=_is_real(qop), abelian_size=1, num_residues=0)


def disorder_average(clean: SpinHalfOperator, spec: dict, T, observables: Sequence = (), *,
                     device: str = "cpu", point_group: str = "auto",
                     log_tag: str = "disorder") -> dict:
    """Disorder average of one cluster: ``clean`` is the cluster Hamiltonian without the random
    field, ``observables`` native qed operators. Returns cluster totals ``energy``,
    ``specific_heat``, ``entropy``, ``free_energy`` [n_T], ``observables`` [n_obs, n_T], their
    standard errors ``std_error`` (dict with the same keys; None for a single realization) and
    ``samples``."""
    from ..run.NLC_sum import spectrum_thermodynamics
    from .engine import full_spectrum, resolve_cluster_symmetry, thermal_exact
    from .oftlm import spinhalf_to_qed

    n = int(clean.num_sites)
    T = np.asarray(T, dtype=np.float64)
    ts = realizations(spec, n)
    n_s = ts.shape[0]
    if n >= 16:
        logging.warning("[%s] N=%d: %d dense solves of dimension 2^%d with no spatial symmetry",
                        log_tag, n, n_s, n)
    t0 = time.monotonic()
    mean = m2 = None
    for k, t in enumerate(ts):
        op = SpinHalfOperator(n, list(clean.single), list(clean.two))
        qop = spinhalf_to_qed(add_transverse_field(op, t))
        cs = resolve_cluster_symmetry(qop) if is_deterministic(spec) else _no_spatial_symmetry(qop)
        if observables:
            r = thermal_exact(qop, cs, T, list(observables), device=device,
                              point_group=point_group, log_tag=log_tag, verbose=False)
            rows = [r["energy"], r["specific_heat"], r["entropy"], r["free_energy"],
                    *np.asarray(r["observables"], dtype=float)]
        else:
            ev = full_spectrum(qop, cs, device=device, point_group=point_group,
                               log_tag=log_tag, verbose=False)
            th = spectrum_thermodynamics(ev, T)
            rows = [th["energy"], th["specific_heat"], th["entropy"], th["free_energy"]]
        x = np.asarray(rows, dtype=np.float64)
        if mean is None:                       # Welford: running mean and sum of squares
            mean, m2 = x.copy(), np.zeros_like(x)
        else:
            d = x - mean
            mean += d / (k + 1)
            m2 += d * (x - mean)
    err = np.sqrt(m2 / (n_s - 1) / n_s) if n_s > 1 else None
    logging.info("[%s] N=%d disorder average (%s, width %g, centre %g, cutoff %s, phase %s): "
                 "%d realization(s), %.2fs", log_tag, n, spec["dist"], spec["width"],
                 spec["center"], spec.get("cutoff"), spec["phase"], n_s, time.monotonic() - t0)
    keys = ("energy", "specific_heat", "entropy", "free_energy")
    out = {k: mean[i] for i, k in enumerate(keys)}
    out["observables"] = mean[4:]
    out["std_error"] = None if err is None else {**{k: err[i] for i, k in enumerate(keys)},
                                                 "observables": err[4:]}
    out["samples"] = n_s
    return out
