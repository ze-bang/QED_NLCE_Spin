"""The dense-ED engine: ONE symmetry resolution, ONE feasibility plan, ONE solve call -- all on
the QED_Spin library (qed >= 0.7: five verbs over one ``qed.Symmetry``).

* :func:`resolve_cluster_symmetry` -- a single detection point. One memoised
  ``qed.find_symmetries`` call yields a ``qed.Symmetries`` (the closed abelian group, normal in
  the spatial group, plus one residue per coset, so the little-group engine keeps the WHOLE point
  group), and ``_core.sectors.sz_content`` the Sz content (U(1), Sz parity, neither). The router
  and the solver both consume this one object; they cannot disagree.

* :func:`plan_exact_solve` -- block-aware feasibility of the exact full-spectrum tier. The largest
  dense block is bounded RIGOROUSLY from above, with no solve: every momentum sector of the
  abelian group A has dimension

      dim_k = |A|^-1 sum_a chi_k(a)* tr_V(U_a)  <=  |A|^-1 sum_a |tr_V(U_a)|,

  and tr_V(U_a) on an Sz sector (parity half, full space) is read from a's cycle type: the
  coefficient of x^n_up in prod_cycles (1 + x^len) (the parity-filtered sum, or 2^#cycles). A
  group sector of a little group is never larger than its star's momentum sector, and the spin
  flip only splits blocks further, so the bound holds for every block the engine builds. (qed 0.5
  retired the ``plan_only`` probe the previous version used; this bound is exact arithmetic and
  costs microseconds.)

* :func:`full_spectrum` -- one ``qed.spectrum`` call with the resolved ``Symmetries`` and every
  discrete toggle on ``"auto"``: Sz (or Sz parity) sectors, momenta, the non-abelian little-group
  irreps, the spin flip and the antiunitary folds all engage inside QED. The result's
  ``energies`` repeat each level by its multiplicity, so their count must be 2^N -- checked.

The pure-Python solver (``tests/oracle/``) remains the correctness oracle; nothing here calls it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from math import comb
from typing import Optional

import numpy as np

__all__ = [
    "ClusterSymmetry",
    "ExactPlan",
    "QED_MIN_VERSION",
    "resolve_cluster_symmetry",
    "plan_exact_solve",
    "full_spectrum",
    "thermal_exact",
    "max_block_bound",
]

#: The engine targets the qed >= 0.7 surface (qed.spectrum / qed.Symmetry / qed.Symmetries).
QED_MIN_VERSION = (0, 7, 0)


@dataclass(frozen=True)
class ClusterSymmetry:
    """Everything the router and solver need to know about one cluster's symmetry, resolved once."""

    spatial: Optional[object]   # qed.Symmetries (abelian group + residues) or None
    sz_conserved: bool          # U(1) Sz
    sz_parity: bool             # every term shifts Sz by an even amount (and not U(1))
    real: bool                  # every coefficient real -> K folds, real dense blocks
    abelian_size: int           # |A| of the closed abelian group (>= 1)
    num_residues: int           # cosets of A in the spatial group, beside A itself
    diagnostics: tuple = ()     # (code, message) pairs from find_symmetries

    # Backward-compatible names used by callers and logs of the previous engine.
    @property
    def num_star_perms(self) -> int:
        return self.num_residues

    @property
    def time_reversal(self) -> bool:
        return self.real


@dataclass(frozen=True)
class ExactPlan:
    """Feasibility verdict for the exact full-spectrum tier."""

    feasible: bool
    sector: int                 # largest raw (Sz | parity | full) sector
    max_block: int              # rigorous upper bound on the largest dense block
    block_exact: bool           # True: max_block is the cycle-type bound (always, since qed 0.7)
    is_real: bool               # real dtype (K) vs complex
    need_bytes: int
    reason: str


def _mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 8 << 30  # conservative fallback


def _qed():
    """Import qed and refuse a build older than the surface this engine is written for."""
    import qed
    ver = tuple(int(x) for x in str(getattr(qed, "__version__", "0")).split(".")[:3] if x.isdigit())
    if ver < QED_MIN_VERSION or not all(hasattr(qed, a) for a in ("spectrum", "Symmetry", "Symmetries",
                                                                   "find_symmetries", "thermal")):
        raise ImportError(
            f"qed {getattr(qed, '__version__', '?')} at {qed.__file__} is too old for this engine "
            f"(needs >= {'.'.join(map(str, QED_MIN_VERSION))}: qed.spectrum / qed.Symmetry). Pin a "
            "QED_Spin >= 0.7 build via QED_PYTHONPATH (e.g. qed_builds/main-<sha>/python).")
    return qed


def _is_real(qop) -> bool:
    """Every canonical coefficient real (relative to the largest): H real in the Sz basis -> K."""
    terms = qop.terms()
    if not terms:
        return True
    cs = np.array([complex(t[0]) for t in terms])
    return bool(np.max(np.abs(cs.imag)) <= 1e-10 * max(np.max(np.abs(cs)), 1e-300))


def resolve_cluster_symmetry(qop, *, verbose: bool = False) -> ClusterSymmetry:
    """ONE symmetry-resolution call per cluster (``qed.find_symmetries`` memoises on the
    operator's term content)."""
    qed = _qed()
    from qed import _core

    content = _core.sectors.sz_content(qop)
    u1 = content == _core.sectors.SzContent.U1
    parity = content == _core.sectors.SzContent.Parity

    spatial, diags = None, ()
    try:
        found = qed.find_symmetries(qop, verbose=verbose)
        diags = tuple(tuple(d) for d in getattr(found, "diagnostics", []) or [])
        if len(found.abelian) > 1 or len(found.residues) > 0:
            spatial = found
    except ImportError:
        # pynauty missing: no spatial projection, the Sz/flip/fold toggles still apply.
        spatial = None

    ab = len(spatial.abelian) if spatial is not None else 1
    res = len(spatial.residues) if spatial is not None else 0
    return ClusterSymmetry(spatial=spatial, sz_conserved=bool(u1), sz_parity=bool(parity),
                           real=_is_real(qop), abelian_size=max(1, ab), num_residues=res,
                           diagnostics=diags)


def _cycle_lengths(perm) -> list:
    n = len(perm); seen = [False] * n; out = []
    for i in range(n):
        if not seen[i]:
            L, j = 0, i
            while not seen[j]:
                seen[j] = True; j = perm[j]; L += 1
            out.append(L)
    return out


def _fixed_count_poly(cycle_type, n: int) -> np.ndarray:
    """Coefficients of prod_cycles (1 + x^len): entry m = basis states with m up spins that a
    permutation of this cycle type fixes. int64 is exact up to C(62, 31)."""
    poly = np.zeros(n + 1, dtype=np.int64); poly[0] = 1
    for L in cycle_type:
        poly[L:] = poly[L:] + poly[:n + 1 - L].copy()
    return poly


def max_block_bound(cs: ClusterSymmetry, n: int) -> int:
    """Rigorous upper bound on the largest block the engine builds (see module docstring). The
    trace of U_a on a subspace depends only on a's cycle type, so each distinct type is counted
    once (a group of thousands of elements has a handful of types)."""
    n_up = n // 2 if cs.sz_conserved else -1
    if cs.spatial is None:
        return comb(n, n_up) if n_up >= 0 else ((1 << n) // 2 if cs.sz_parity else 1 << n)
    from collections import Counter
    types = Counter(tuple(sorted(_cycle_lengths(a))) for a in cs.spatial.abelian)
    order = sum(types.values())
    halves = [0, 0]                                  # sum |tr| on the even / odd up-spin halves
    tot = 0
    for ct, mult in types.items():
        poly = _fixed_count_poly(ct, n)
        if n_up >= 0:
            tot += mult * int(poly[n_up])
        else:
            halves[0] += mult * int(poly[0::2].sum()); halves[1] += mult * int(poly[1::2].sum())
    if n_up < 0:
        if cs.sz_parity:
            tot = max(halves)                        # the larger of the two parity halves' bounds
        else:
            tot = sum(mult * (1 << len(ct)) for ct, mult in types.items())
    return int(max(1, -(-tot // order)))             # ceil


def plan_exact_solve(qop, cs: ClusterSymmetry, options, *, log_tag: str = "engine") -> ExactPlan:
    """Block-aware feasibility of the EXACT full-spectrum tier.

    The raw Hilbert dimension is the wrong gate: what the dense eigensolver faces is the largest
    SYMMETRY BLOCK -- C(N, N/2) for Sz-conserving models (2^N / 2 under Sz parity, 2^N
    otherwise), divided by the spatial reduction, in real arithmetic when H is real. Deep NLCE
    orders are noise-dominated under any stochastic solver, so every cluster that CAN be exact MUST
    be: the plan uses a rigorous upper bound on the largest block (:func:`max_block_bound`), never
    an average.
    """
    n = int(qop.num_sites)
    if cs.sz_conserved:
        sector = comb(n, n // 2)
    elif cs.sz_parity:
        sector = (1 << n) // 2
    else:
        sector = 1 << n
    t0 = time.monotonic()
    block = max_block_bound(cs, n)
    limit = int(getattr(options, "exact_max_block", 120_000))
    sector_limit = int(getattr(options, "exact_max_sector", 800_000))
    avail = _mem_available_bytes()
    bytes_per = (8 if cs.real else 16) * 1.25
    need = int(block * block * bytes_per)
    ok = block <= limit and sector <= sector_limit and need <= 0.8 * avail
    reason = (
        f"N={n} sz_conserved={cs.sz_conserved} sz_parity={cs.sz_parity} sector={sector:,} "
        f"|A|={cs.abelian_size} residues={cs.num_residues} block<={block:,} "
        f"{'real' if cs.real else 'complex'} need~{need / 2**30:.1f} GB avail~{avail / 2**30:.1f} GB "
        f"exact_max_block={limit} exact_max_sector={sector_limit} "
        f"(bound {1e3 * (time.monotonic() - t0):.1f} ms)"
    )
    logging.info("[%s] exact-tier plan: %s -> %s", log_tag, reason, "EXACT" if ok else "OFTLM")
    return ExactPlan(feasible=ok, sector=sector, max_block=block, block_exact=True,
                     is_real=cs.real, need_bytes=need, reason=reason)


def _symmetry(qed, cs: ClusterSymmetry, point_group: str):
    pg = str(point_group).lower()
    if pg not in ("auto", "off", "on", "true", "false"):
        raise ValueError(f"point_group must be 'auto' or 'off', got {point_group!r}")
    return pg, qed.Symmetry(spatial=cs.spatial, sz="auto", spin_flip="auto", time_reversal="auto",
                            point_group=pg in ("auto", "on", "true"))


def _device_or_host(qed, solve, device: str, what: str, log_tag: str, n: int):
    """``solve(device)``; if a non-host device solve fails with ``qed.errors.ResourceLimit``,
    ``solve("cpu")`` instead. A device solve can fail where the host one does not (an October-2026
    QED_Spin 0.7.1 build returned cuSOLVER error 7 for every block on the little-group GPU lane; a
    later 0.7.1 build solves those blocks on the device; a block too large for the device). The
    result does not depend on the device, so the cluster is solved on the host. Any other error,
    and every error under ``device="cpu"``, propagates."""
    try:
        return solve(device)
    except qed.errors.ResourceLimit as exc:
        if str(device).lower() == "cpu":
            raise
        logging.warning("[%s] N=%d %s on device=%s failed (%s); retrying on the host",
                        log_tag, n, what, device, exc)
        return solve("cpu")


def thermal_exact(qop, cs: ClusterSymmetry, T, observables=(), *, device: str = "cpu",
                  point_group: str = "auto", log_tag: str = "engine", verbose: bool = True) -> dict:
    """Exact thermodynamics AND thermal averages <O>(T) of ``observables`` (native qed operators)
    on the grid ``T``, from every symmetry block's eigenpairs (``qed.thermal(method="exact")``
    with the same resolved symmetry as :func:`full_spectrum`). Returns cluster totals
    ``energy, specific_heat, entropy, free_energy`` and ``observables`` [n_obs, n_T] (real).
    A failed device solve is retried on the host (:func:`_device_or_host`). ``verbose=False``
    logs the timing line at DEBUG (disorder samples call this once per realization)."""
    qed = _qed()
    pg, sym = _symmetry(qed, cs, point_group)
    t0 = time.monotonic()
    T = [float(t) for t in T]
    obs = list(observables) if observables else None
    res = _device_or_host(
        qed, lambda dev: qed.thermal(qop, T, method="exact", sym=sym, device=dev, observables=obs),
        device, "exact thermal", log_tag, int(qop.num_sites))
    Tout = np.asarray(res.T, dtype=np.float64)
    if Tout.shape[0] != len(T) or not np.allclose(Tout, T, rtol=1e-12, atol=0):
        raise RuntimeError(f"[{log_tag}] qed.thermal returned a different temperature grid")
    O = np.zeros((0, len(T)))
    if observables:
        Oc = np.asarray(res.O, dtype=complex)
        scale = max(1.0, float(np.max(np.abs(Oc.real))) if Oc.size else 1.0)
        if Oc.size and float(np.max(np.abs(Oc.imag))) > 1e-8 * scale:
            raise RuntimeError(f"[{log_tag}] thermal average of a Hermitian observable has an "
                               f"imaginary part {float(np.max(np.abs(Oc.imag))):.3g}")
        O = Oc.real
    log = logging.info if verbose else logging.debug
    log("[%s] N=%d exact thermal (|A|=%d, residues=%d, point_group=%s, %d observables): "
                 "%.2fs", log_tag, int(qop.num_sites), cs.abelian_size, cs.num_residues, pg,
                 len(observables or ()), time.monotonic() - t0)
    return {"energy": np.asarray(res.E, float), "specific_heat": np.asarray(res.C, float),
            "entropy": np.asarray(res.entropy, float), "free_energy": np.asarray(res.F, float),
            "observables": O, "e0": float(res.e0)}


def full_spectrum(qop, cs: ClusterSymmetry, *, device: str = "cpu", point_group: str = "auto",
                  log_tag: str = "engine", verbose: bool = True) -> np.ndarray:
    """Complete sorted eigenvalue spectrum via ONE ``qed.spectrum`` call carrying the resolved
    symmetry. ``point_group``: ``"auto"`` keeps the residues (little-group irreps), ``"off"``
    only the abelian part (the momenta); Sz / parity, the spin flip and the antiunitary folds are
    on ``"auto"`` either way. A failed device solve is retried on the host
    (:func:`_device_or_host`). ``verbose=False`` logs the timing line at DEBUG."""
    qed = _qed()
    n = int(qop.num_sites)
    pg, sym = _symmetry(qed, cs, point_group)
    t0 = time.monotonic()
    res = _device_or_host(qed, lambda dev: qed.spectrum(qop, sym=sym, device=dev),
                          device, "spectrum", log_tag, n)
    evals = np.sort(np.asarray(res.energies, dtype=np.float64))
    expected = 1 << n
    if evals.shape[0] != expected:
        raise RuntimeError(
            f"[{log_tag}] qed.spectrum returned {evals.shape[0]} eigenvalues for N={n} sites, "
            f"expected {expected} (2**N) -- symmetry reduction dropped or duplicated states.")
    log = logging.info if verbose else logging.debug
    log("[%s] N=%d exact spectrum via qed.spectrum (|A|=%d, residues=%d, point_group=%s, "
                 "time_reversal=%s): %d eigenvalues, %.2fs", log_tag, n, cs.abelian_size,
                 cs.num_residues, pg, res.time_reversal, evals.shape[0], time.monotonic() - t0)
    return evals
