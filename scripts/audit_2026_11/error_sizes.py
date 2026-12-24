"""Size of the pre-audit errors on C(T) per site, for the audit report.

(a) bond set: XXZ zero field (Jzz=1, Jpm=0.15), order 5, legacy cluster set (periodic generator,
    topology dedup, induced bonds, no site clusters) vs the corrected expansion.
(b) dedup with Jpmpm != 0: zero field (Jzz=1, Jpm=0.1, Jpmpm=0.2), order 4, topology vs coloured.
(c) Euler formula: old vs corrected Euler on the corrected partial sums of (b).
"""
import itertools
import numpy as np
from qed_nlce.ed.oftlm import spinhalf_to_qed
from qed_nlce.ed.engine import full_spectrum, resolve_cluster_symmetry
from qed_nlce.hamiltonians.cluster import ClusterData
from qed_nlce.hamiltonians.pyrochlore import build_pyrochlore_operator, dedup_plan
from qed_nlce.prep.pyrochlore_animals import classify, tet_sites, site_position
from qed_nlce.run.NLC_sum import spectrum_thermodynamics
from qed_nlce.core.resummation import euler_sum, partial_sums_from_orders
import qed_nlce.prep.generate_pyrochlore_clusters as G

T = np.logspace(np.log10(0.1), np.log10(20), 60)


def cd_from_class(c):
    sites = c.sites(); idx = {s: i for i, s in enumerate(sites)}
    cd = ClusterData(cluster_id=c.cid, order=c.order, multiplicity=float(c.multiplicity), n_sites=len(sites))
    cd.sublattice = {i: s[3] for s, i in idx.items()}
    if c.order:
        cd.tetrahedra = [tuple(idx[s] for s in tet_sites(t)) for t in c.rep]
        cd.edges = [e for tv in cd.tetrahedra for e in itertools.combinations(tv, 2)]
    return cd


def C_of(cd, p):
    q = spinhalf_to_qed(build_pyrochlore_operator(cd, **p))
    return spectrum_thermodynamics(full_spectrum(q, resolve_cluster_symmetry(q)), T)["specific_heat"]


def nlce(cs, p):
    W, by = {}, {}
    for i, c in enumerate(cs.classes):
        W[i] = C_of(cd_from_class(c), p) - sum(y * W[j] for j, y in c.subclusters.items())
        by[c.order] = by.get(c.order, 0) + float(c.multiplicity) * W[i]
    return partial_sums_from_orders(by)[1]


def J(Jzz, Jpm, Jpmpm):
    return dict(Jxx=-2 * Jpm + 2 * Jpmpm, Jyy=-2 * Jpm - 2 * Jpmpm, Jzz=Jzz)


# (a) legacy cluster set with induced bonds
p = J(1.0, 0.15, 0.0)
new = nlce(classify(5, mode="topology", site_clusters=True), p)          # orders 0..5
lat, pos, tets = G.create_pyrochlore_lattice(7)
tg = G.build_tetrahedron_graph(tets)
cl, mults, _ = G.generate_clusters(tg, 5)
sub = G.identify_subclusters(cl, tg)
W, by, nbonds = {}, {}, []
for i, c in enumerate(cl):
    info = G.extract_cluster_info(lat, pos, tets, c)
    nodes = sorted(info["vertices"]); ix = {v: k for k, v in enumerate(nodes)}
    cd = ClusterData(cluster_id=i, order=len(c), multiplicity=mults[i], n_sites=len(nodes))
    cd.sublattice = {ix[v]: v % 4 for v in nodes}
    cd.edges = [(ix[u], ix[v]) for u, v in info["edges"]]       # induced bonds, no tetrahedra
    nbonds.append((len(c), len(cd.edges), 6 * len(c)))
    W[i] = C_of(cd, p) - sum(y * W[j] for j, y in sub[i])
    by[len(c)] = by.get(len(c), 0) + mults[i] * W[i]
old = partial_sums_from_orders(by)[1]                                    # orders 1..5
print("(a) legacy reps (order, bonds, tetrahedron bonds):", nbonds)
for k, t in enumerate(T):
    if k % 6 == 0:
        print(f"  T={t:7.3f}  C5_new={new[5, k]:.6f}  C5_old={old[4, k]:.6f}  rel={abs(old[4, k] / new[5, k] - 1):.2e}"
              f"   C4 new/old: {new[4, k]:.6f} {old[3, k]:.6f}")

# (b) topology vs coloured with Jpmpm
p = J(1.0, 0.1, 0.2)
mode, perms = dedup_plan(dict(p, h=0.0))
col = nlce(classify(4, mode=mode, color_perms=perms, site_clusters=True), p)
top = nlce(classify(4, mode="topology", site_clusters=True), p)
print("(b) dedup", mode, len(perms))
for k, t in enumerate(T):
    if k % 6 == 0:
        print(f"  T={t:7.3f}  C4_col={col[4, k]:.6f}  C4_top={top[4, k]:.6f}  rel={abs(top[4, k] / col[4, k] - 1):.2e}")


# (c) Euler
def euler_before_fix(S, l=3):
    n = len(S); inc = np.diff(S, axis=0, prepend=np.zeros_like(S[:1]))
    lu = min(l, max(2, n - 3)); base = S[n - lu - 1]; tail = list(inc[n - lu:])
    rows = [tail]
    for _ in range(len(tail) - 1):
        rows.append([rows[-1][i + 1] - rows[-1][i] for i in range(len(rows[-1]) - 1)])
    return base + sum(r[0] / 2 ** (k + 1) for k, r in enumerate(rows) if r)


seq_old = np.vstack([np.zeros_like(col[0]), col[1:]])      # old kernel: S_0 = 0 placeholder, orders 1..4
eo, en = euler_before_fix(seq_old), euler_sum(col[1:], 3)
print("(c) Euler on (b), coloured")
for k, t in enumerate(T):
    if k % 6 == 0:
        print(f"  T={t:7.3f}  bare4={col[4, k]:.6f}  euler_new={en[k]:.6f}  euler_before_fix={eo[k]:.6f}")
