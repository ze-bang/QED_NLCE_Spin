"""Connected clusters of a :class:`~qed_nlce.spinmodel.lattice.LatticeModel` on the infinite lattice: enumeration up
to an order, grouping into distinct clusters with their lattice constants, and subcluster counts.

* **Embeddings.** A cluster is a connected set of units (sites, bonds or plaquette instances, by expansion). Sets
  that differ by a lattice translation are one *embedding class*; there is exactly one of each per unit cell, so
  the number of classes of a distinct cluster is its count per unit cell, and ``L = count / n_basis`` its count per
  site. Sets are grown one unit at a time from a single unit and brought to a translation-invariant form (the
  smallest unit cell moved to the origin), which enumerates every connected set once.
* **Distinct clusters.** Two embeddings are the same cluster when a relabelling of sites maps one Hamiltonian onto
  the other term by term (coefficients and the operator on each site) and maps units onto units. The test is a
  nauty canonical certificate of a coloured graph: site vertices (coloured by the site's own terms), one vertex per
  multi-site product (coloured by its coefficient) joined to one vertex per (product, site) incidence (coloured by
  the operator acting on that site), and one vertex per unit. Equal certificates mean equal spectra, so the
  merge is exact for every model; it never relies on a symmetry the Hamiltonian might not have.
* **Subclusters.** Every connected proper subset of a cluster's units is itself an enumerated embedding, so its
  distinct cluster is a dictionary lookup. Unit expansions add the single sites (order 0).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .lattice import LatticeModel

__all__ = ["Cluster", "ClusterSet", "enumerate_clusters", "hamiltonian_key"]


def _clabel(c: complex, scale: float) -> str:
    re = round(c.real / scale, 11) + 0.0
    im = round(c.imag / scale, 11) + 0.0
    return f"{re!r},{im!r}"


def hamiltonian_key(n_sites: int, products, scale: float, units=None):
    """Canonical key of a cluster Hamiltonian (and of its units) up to relabelling of sites (module docstring).
    ``products``: [(c, ((op, i), ...))]; ``units``: [tuple of site indices] or None."""
    import pynauty

    colour = defaultdict(list)
    adj = defaultdict(set)
    site_terms = [[] for _ in range(n_sites)]
    nv = n_sites
    for c, ops in products:
        sites = sorted({i for _, i in ops})
        if len(sites) == 1:
            site_terms[sites[0]].append(_clabel(c, scale) + ":" + ".".join(o for o, _ in ops))
            continue
        p = nv
        nv += 1
        colour["p" + _clabel(c, scale)].append(p)
        for s in sites:
            v = nv
            nv += 1
            colour["i" + ".".join(o for o, i in ops if i == s)].append(v)
            adj[p].add(v)
            adj[v].add(s)
    for s in range(n_sites):
        colour["s" + "|".join(sorted(site_terms[s]))].append(s)
    for u in units or ():
        v = nv
        nv += 1
        colour[f"u{len(u)}"].append(v)
        for s in u:
            adj[v].add(s)
    labels = sorted(colour)
    sym = {v: sorted(w) for v, w in adj.items()}
    for v, ws in list(sym.items()):
        for w in ws:
            sym.setdefault(w, [])
            if v not in sym[w]:
                sym[w].append(v)
    g = pynauty.Graph(nv, directed=False, adjacency_dict={v: list(w) for v, w in sym.items()},
                      vertex_coloring=[set(colour[k]) for k in labels])
    return (n_sites, tuple((k, len(colour[k])) for k in labels), pynauty.certificate(g))


@dataclass
class Cluster:
    cid: int
    order: int
    n_sites: int
    count: int                      # embeddings per unit cell
    L: float                        # embeddings per site
    rep: frozenset                  # one embedding: units (tid, cell); order 0: frozenset({("site", b)})
    sites: list = field(default_factory=list)
    products: list = field(default_factory=list)
    sub: dict = field(default_factory=dict)     # cid -> number of embeddings in this cluster


@dataclass
class ClusterSet:
    model: LatticeModel
    max_order: int
    clusters: list
    embeddings_per_order: dict      # order -> embeddings per unit cell (all classes)

    def by_order(self) -> dict:
        out = defaultdict(list)
        for c in self.clusters:
            out[c.order].append(c)
        return dict(sorted(out.items()))

    def table(self) -> list:
        return [{"id": c.cid, "order": c.order, "n_sites": c.n_sites, "count_per_cell": c.count, "L": c.L,
                 "n_terms": len(c.products), "subclusters": {str(k): v for k, v in sorted(c.sub.items())}}
                for c in self.clusters]


def _normalize(units) -> frozenset:
    m = min(cell for _, cell in units)
    return frozenset((tid, tuple(a - b for a, b in zip(cell, m))) for tid, cell in units)


def _grow(model: LatticeModel, S: frozenset):
    for tid, cell in S:
        for tid2, d in model.neighbours[tid]:
            u = (tid2, tuple(a + b for a, b in zip(cell, d)))
            if u not in S:
                yield u


def enumerate_clusters(model: LatticeModel, max_order: int, *, log=None) -> ClusterSet:
    """Every distinct connected cluster up to ``max_order`` units (site expansion: sites), their lattice
    constants and subcluster counts. Unit expansions also hold the order-0 single sites."""
    if max_order < 1:
        raise ValueError("max_order must be at least 1")
    zero = (0,) * model.dim
    nb = model.nb
    scale = model.coeff_scale
    clusters: list = []
    key_to_cid: dict = {}
    class_of: dict = {}             # normalized embedding -> cid
    emb_per_order: dict = {}

    def new_cluster(order, key, rep, sites, prods):
        cid = len(clusters) + 1
        clusters.append(Cluster(cid=cid, order=order, n_sites=len(sites), count=0, L=0.0, rep=rep,
                                sites=sites, products=prods))
        key_to_cid[key] = cid
        return cid

    # order 0: single sites (unit expansions)
    site_cid = {}
    if model.has_site_clusters:
        for b in range(nb):
            prods = model.site_cluster_products(b)
            key = ("site",) + hamiltonian_key(1, prods, scale)
            cid = key_to_cid.get(key)
            if cid is None:
                cid = new_cluster(0, key, frozenset({("site", b)}), [zero + (b,)], prods)
            clusters[cid - 1].count += 1
            site_cid[b] = cid
        emb_per_order[0] = nb

    level = {_normalize([(tid, zero)]) for tid in range(len(model.units))}
    for order in range(1, max_order + 1):
        n_emb = 0
        for S in level:
            if not model.is_connected(S):
                continue
            n_emb += 1
            sites, prods = model.cluster_products(S)
            units = None
            if model.expansion != "site":
                idx = {x: i for i, x in enumerate(sites)}
                units = [tuple(idx[x] for x in model.unit_sites(u)) for u in S]
            key = hamiltonian_key(len(sites), prods, scale, units)
            cid = key_to_cid.get(key)
            if cid is None:
                cid = new_cluster(order, key, S, sites, prods)
            clusters[cid - 1].count += 1
            class_of[S] = cid
        emb_per_order[order] = n_emb
        if log:
            log(f"order {order}: {n_emb} embeddings per cell, "
                f"{sum(1 for c in clusters if c.order == order)} distinct clusters")
        if order < max_order:
            nxt = set()
            for S in level:
                for u in _grow(model, S):
                    nxt.add(_normalize(S | {u}))
            level = nxt

    for c in clusters:
        c.L = c.count / nb

    # subcluster counts
    for c in clusters:
        if c.order == 0:
            continue
        S = c.rep
        sub = Counter()
        if model.has_site_clusters:
            for x in c.sites:
                sub[site_cid[x[-1]]] += 1
        # connected proper subsets of S, grown inside S
        frontier = {frozenset([u]) for u in S}
        k = 1
        while frontier and k < len(S):
            for T in frontier:
                cid = class_of.get(_normalize(T))
                if cid is not None:
                    sub[cid] += 1
                elif model.expansion != "site" or model.is_connected(T):
                    raise RuntimeError(f"cluster {c.cid}: a connected subcluster of order {k} was not enumerated")
            nxt = set()
            for T in frontier:
                for u in _grow(model, T):
                    if u in S:
                        nxt.add(T | {u})
            frontier = nxt
            k += 1
        c.sub = dict(sub)
    return ClusterSet(model=model, max_order=max_order, clusters=clusters, embeddings_per_order=emb_per_order)
