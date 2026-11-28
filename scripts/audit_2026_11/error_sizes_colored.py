"""Bond-set error in COLOURED runs (in-field after 812237c): XXZ Jzz=1, Jpm=0.15, h=0.5 [111], order 5.
Legacy coloured periodic generator with induced bonds vs corrected expansion. Also: do the legacy
topology representatives at orders 6, 7 carry bonds of missing tetrahedra?"""
import itertools
import numpy as np
from qed_nlce.ed.oftlm import spinhalf_to_qed
from qed_nlce.ed.engine import full_spectrum, resolve_cluster_symmetry
from qed_nlce.hamiltonians.cluster import ClusterData
from qed_nlce.hamiltonians.pyrochlore import build_pyrochlore_operator, dedup_plan
from qed_nlce.prep.pyrochlore_animals import classify, tet_sites
from qed_nlce.run.NLC_sum import spectrum_thermodynamics
from qed_nlce.core.resummation import partial_sums_from_orders
import qed_nlce.prep.generate_pyrochlore_clusters as G

T = np.logspace(np.log10(0.1), np.log10(20), 60)
p = dict(Jxx=-0.3, Jyy=-0.3, Jzz=1.0, h=0.5)


def C_of(cd):
    q = spinhalf_to_qed(build_pyrochlore_operator(cd, **p))
    return spectrum_thermodynamics(full_spectrum(q, resolve_cluster_symmetry(q)), T)["specific_heat"]


mode, perms = dedup_plan(p)
cs = classify(5, mode=mode, color_perms=perms, site_clusters=True)
W, by = {}, {}
for i, c in enumerate(cs.classes):
    sites = c.sites(); idx = {s: k for k, s in enumerate(sites)}
    cd = ClusterData(cluster_id=i, order=c.order, multiplicity=1.0, n_sites=len(sites))
    cd.sublattice = {k: s[3] for s, k in idx.items()}
    if c.order:
        cd.tetrahedra = [tuple(idx[s] for s in tet_sites(t)) for t in c.rep]
    W[i] = C_of(cd) - sum(y * W[j] for j, y in c.subclusters.items())
    by[c.order] = by.get(c.order, 0) + float(c.multiplicity) * W[i]
new = partial_sums_from_orders(by)[1]

G._COLOR_SUBLATTICE = True
lat, pos, tets = G.create_pyrochlore_lattice(7)
tg = G.build_tetrahedron_graph(tets)
cl, mults, _ = G.generate_clusters(tg, 5)
sub = G.identify_subclusters(cl, tg)
W, by, extra = {}, {}, 0
for i, c in enumerate(cl):
    info = G.extract_cluster_info(lat, pos, tets, c)
    nodes = sorted(info["vertices"]); ix = {v: k for k, v in enumerate(nodes)}
    cd = ClusterData(cluster_id=i, order=len(c), multiplicity=mults[i], n_sites=len(nodes))
    cd.sublattice = {ix[v]: v % 4 for v in nodes}
    cd.edges = [(ix[u], ix[v]) for u, v in info["edges"]]
    extra += len(cd.edges) > 6 * len(c)
    W[i] = C_of(cd) - sum(y * W[j] for j, y in sub[i])
    by[len(c)] = by.get(len(c), 0) + mults[i] * W[i]
old = partial_sums_from_orders(by)[1]
print("(a') coloured legacy clusters with extra bonds at order <= 5:", extra)
for k, t in enumerate(T):
    if k % 6 == 0:
        print(f"  T={t:7.3f}  C5_new={new[5, k]:.6f}  C5_old={old[4, k]:.6f}  rel={abs(old[4, k] / new[5, k] - 1):.2e}"
              f"   C4 new/old rel={abs(old[3, k] / new[4, k] - 1):.1e}")

G._COLOR_SUBLATTICE = False
for o, L in ((6, 8), (7, 9)):
    lat, pos, tets = G.create_pyrochlore_lattice(L)
    tg = G.build_tetrahedron_graph(tets)
    cl, mults, _ = G.generate_clusters(tg, o)
    bad = []
    for c, m in zip(cl, mults):
        if len(c) < 5:
            continue
        info = G.extract_cluster_info(lat, pos, tets, c)
        if len(info["edges"]) > 6 * len(c):
            bad.append((len(c), m, len(info["edges"]) - 6 * len(c)))
    print(f"legacy topology reps through order {o} with extra bonds (order, L, #extra):", bad)
