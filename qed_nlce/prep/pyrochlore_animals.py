"""Tetrahedron-based NLCE clusters of the pyrochlore lattice, enumerated on the INFINITE lattice.

Geometry
--------
Tetrahedra sit on the diamond lattice: ``(n1, n2, n3, s)`` with ``n`` an FCC cell (primitive
vectors ``a1 = (0, 1/2, 1/2)``, ``a2 = (1/2, 0, 1/2)``, ``a3 = (1/2, 1/2, 0)``) and ``s = 0`` (up) or
``1`` (down). Sites are ``(n1, n2, n3, b)``, ``b`` the sublattice (local [111] axis ``z_b``). The up
tetrahedron of cell ``n`` holds the sites ``(n, b)``; the down tetrahedron of cell ``n`` holds
``(n + e_b, b)`` with ``e_0 = 0`` and ``e_1, e_2, e_3`` the unit cell steps. Two tetrahedra share
at most one site, and they share one exactly when they are diamond neighbours; the shared site's
sublattice is the colour of that diamond bond.

Clusters
--------
A cluster is a connected set of tetrahedra. Its Hamiltonian contains the bonds OF ITS
TETRAHEDRA (all six pairs in each) and the single-site terms of the sites they hold -- not every
bond between two cluster sites: around a hexagonal ring a cluster can contain both ends of a bond
whose own tetrahedron is missing, and including such a bond makes the property non-additive over
disconnected pieces, so disconnected clusters acquire weights the expansion never sums (the
partial sums are then wrong from order 5 on). With tetrahedron bonds only, H(cluster) is a sum of
tetrahedron and site terms and the linked-cluster theorem holds.

The expansion starts at order 0 with single SITES (one cluster per sublattice class), so that
every site term is counted once at every order (without it the order-1 partial sum contains every
site twice: entropy 2 ln 2, Zeeman energy doubled).

Enumeration: Redelmeier's algorithm grows every FIXED animal (connected set up to translation)
exactly once, rooted at its lexicographically smallest tetrahedron, from the two tetrahedra of one
unit cell. There is no finite periodic lattice, hence no wrap-around, no lattice-size parameter
and no duplicate generation. Per pyrochlore site (4 per cell), a class of fixed animals with
``count`` members has lattice constant ``L = count / 4``.

Deduplication (``classify``):

* ``mode="topology"``: tetrahedron-graph isomorphism. Exact only when H depends on the site
  graph alone (XXZ in zero field: Jzz, Jpm; no Jpmpm, no field, no sublattice-dependent terms).
* ``mode="colored"``: isomorphism of the tetrahedron graph with bond colours (shared-site
  sublattice). The coloured graph fixes the cluster geometry up to translation and inversion,
  neither of which changes any sublattice label, so this is exact for every Hamiltonian that
  depends on sublattice labels and connectivity. ``color_perms`` additionally identifies clusters
  whose colourings differ by a sublattice permutation pi; that is exact only if relabelling the
  sublattices by pi maps the Hamiltonian (and every measured observable) onto itself up to a
  global unitary or antiunitary transformation -- see
  :func:`qed_nlce.hamiltonians.pyrochlore.sublattice_symmetries`, which finds them.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "E_STEP", "A_CELL", "BASIS",
    "tet_sites", "tet_neighbours",
    "enumerate_fixed_animals",
    "ClusterClass", "ClusterSet",
    "classify", "site_orbits",
]

UP, DOWN = 0, 1
E_STEP = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
A_CELL = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
BASIS = np.array([[0.125, 0.125, 0.125], [0.125, -0.125, -0.125],
                  [-0.125, 0.125, -0.125], [-0.125, -0.125, 0.125]])
IDENTITY = (0, 1, 2, 3)


def tet_sites(t) -> list:
    """The four sites ``(n1, n2, n3, b)`` of tetrahedron ``t``, ordered by sublattice ``b``."""
    n1, n2, n3, s = t
    if s == UP:
        return [(n1, n2, n3, b) for b in range(4)]
    return [(n1 + E_STEP[b][0], n2 + E_STEP[b][1], n3 + E_STEP[b][2], b) for b in range(4)]


def tet_neighbours(t) -> list:
    """``[(neighbour, b)]``: the four diamond neighbours and the sublattice of the shared site."""
    n1, n2, n3, s = t
    if s == UP:
        return [((n1 - E_STEP[b][0], n2 - E_STEP[b][1], n3 - E_STEP[b][2], DOWN), b) for b in range(4)]
    return [((n1 + E_STEP[b][0], n2 + E_STEP[b][1], n3 + E_STEP[b][2], UP), b) for b in range(4)]


def site_position(site) -> np.ndarray:
    n1, n2, n3, b = site
    return n1 * A_CELL[0] + n2 * A_CELL[1] + n3 * A_CELL[2] + BASIS[b]


def enumerate_fixed_animals(max_order: int) -> Iterable[tuple]:
    """Yield every connected set of 1..max_order tetrahedra once per translation class, as a
    tuple of tetrahedra whose smallest element lies in cell (0, 0, 0) (Redelmeier's algorithm)."""
    for root in ((0, 0, 0, UP), (0, 0, 0, DOWN)):
        reached = {root}
        animal: list = []

        def grow(untried):
            untried = list(untried)
            while untried:
                c = untried.pop()
                animal.append(c)
                yield tuple(animal)
                if len(animal) < max_order:
                    new = []
                    for nb, _b in tet_neighbours(c):
                        if nb > root and nb not in reached:
                            reached.add(nb)
                            new.append(nb)
                    yield from grow(untried + new)
                    for nb in new:
                        reached.discard(nb)
                animal.pop()

        yield from grow([root])


# ----------------------------------------------------------------------------- certificates


def _coloured_edges(tets: Sequence) -> list:
    """Bonds of the tetrahedron graph inside ``tets`` as (i, j, colour), indices into ``tets``."""
    idx = {t: i for i, t in enumerate(tets)}
    out = []
    for i, t in enumerate(tets):
        for nb, b in tet_neighbours(t):
            j = idx.get(nb)
            if j is not None and j > i:
                out.append((i, j, b))
    return out


def _certificate(n: int, edges: list, colored: bool, perm=IDENTITY) -> bytes:
    """nauty certificate of the (coloured) tetrahedron graph; colours relabelled by ``perm``."""
    import pynauty
    if not colored:
        adj = {k: [] for k in range(n)}
        for i, j, _b in edges:
            adj[i].append(j)
        g = pynauty.Graph(n, adjacency_dict=adj)
        return bytes([n]) + pynauty.certificate(g)
    m = len(edges)
    adj = {k: [] for k in range(n + m)}
    classes = [set(range(n)), set(), set(), set(), set()]
    for e, (i, j, b) in enumerate(edges):
        x = n + e
        adj[i].append(x)
        adj[j].append(x)
        classes[1 + perm[b]].add(x)
    present = [k for k in range(5) if classes[k]]
    g = pynauty.Graph(n + m, adjacency_dict=adj, vertex_coloring=[classes[k] for k in present])
    return bytes([n, m] + present) + pynauty.certificate(g)


def _class_key(tets: Sequence, colored: bool, perms: Sequence) -> bytes:
    edges = _coloured_edges(tets)
    n = len(tets)
    if not colored:
        return _certificate(n, edges, False)
    return min(_certificate(n, edges, True, p) for p in perms)


def _normalise(tets: Iterable) -> tuple:
    """Translate so that the smallest tetrahedron lies in cell (0, 0, 0); sorted tuple."""
    ts = sorted(tets)
    o = ts[0]
    return tuple((t[0] - o[0], t[1] - o[1], t[2] - o[2], t[3]) for t in ts)


def _connected(tets: Sequence) -> bool:
    s = set(tets)
    start = tets[0]
    seen = {start}
    stack = [start]
    while stack:
        c = stack.pop()
        for nb, _b in tet_neighbours(c):
            if nb in s and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(s)


def site_orbits(colored: bool, perms: Sequence) -> list:
    """Sublattice classes of the order-0 single-site clusters."""
    if not colored:
        return [(0, 1, 2, 3)]
    orbits, seen = [], set()
    for b in range(4):
        if b in seen:
            continue
        orb = sorted({p[b] for p in perms} | {b})
        # close under the group (perms is a group, but be safe for generator lists)
        changed = True
        while changed:
            changed = False
            for p in perms:
                for x in list(orb):
                    if p[x] not in orb:
                        orb.append(p[x]); changed = True
        orb = tuple(sorted(orb))
        seen.update(orb)
        orbits.append(orb)
    return orbits


# ----------------------------------------------------------------------------- classes


@dataclass
class ClusterClass:
    order: int                      # number of tetrahedra (0: single site)
    key: bytes                      # canonical certificate (order 0: the sublattice orbit)
    rep: tuple                      # representative: tetrahedra (order >= 1) or (site,) for order 0
    count: int = 0                  # fixed animals per unit cell (order 0: sites per cell)
    subclusters: dict = field(default_factory=dict)   # class index -> Y_cs
    cid: int = 0                    # 1-based id assigned on output

    @property
    def multiplicity(self) -> Fraction:
        """Lattice constant per pyrochlore site."""
        return Fraction(self.count, 4)

    def sites(self) -> list:
        if self.order == 0:
            return [self.rep[0]]
        out, seen = [], set()
        for t in self.rep:
            for s in tet_sites(t):
                if s not in seen:
                    seen.add(s)
                    out.append(s)
        return out


@dataclass
class ClusterSet:
    classes: list
    colored: bool
    perms: tuple
    site_clusters: bool

    def by_order(self) -> dict:
        d = defaultdict(list)
        for c in self.classes:
            d[c.order].append(c)
        return d


def classify(max_order: int, *, mode: str = "colored", color_perms: Optional[Sequence] = None,
             site_clusters: bool = True, progress=None) -> ClusterSet:
    """Enumerate, deduplicate and build the subcluster table up to ``max_order`` tetrahedra."""
    if mode not in ("colored", "topology"):
        raise ValueError(f"mode must be 'colored' or 'topology', got {mode!r}")
    colored = mode == "colored"
    perms = tuple(tuple(int(x) for x in p) for p in (color_perms or [IDENTITY]))
    if IDENTITY not in perms:
        perms = (IDENTITY,) + perms
    for p in perms:
        if sorted(p) != [0, 1, 2, 3]:
            raise ValueError(f"not a permutation of the four sublattices: {p}")

    classes: list = []
    index: dict = {}
    # order 0: single sites
    if site_clusters:
        for orb in site_orbits(colored, perms):
            cc = ClusterClass(order=0, key=bytes([255]) + bytes(orb), rep=((0, 0, 0, orb[0]),),
                              count=len(orb))
            index[(0, cc.key)] = len(classes)
            classes.append(cc)

    for animal in enumerate_fixed_animals(max_order):
        key = _class_key(animal, colored, perms)
        k = (len(animal), key)
        i = index.get(k)
        if i is None:
            index[k] = i = len(classes)
            classes.append(ClusterClass(order=len(animal), key=key, rep=_normalise(animal)))
        classes[i].count += 1
    if progress:
        progress(f"enumerated {sum(c.count for c in classes if c.order)} fixed animals, "
                 f"{len(classes)} classes")

    # Subcluster multiplicities Y_cs: connected proper subsets of the representative, by class.
    memo: dict = {}
    site_class = {}
    if site_clusters:
        for i, c in enumerate(classes):
            if c.order == 0:
                for b in struct_orbit(c.key):
                    site_class[b] = i
    for c in classes:
        if c.order == 0:
            continue
        ys: dict = defaultdict(int)
        if site_clusters:
            for s in c.sites():
                ys[site_class[s[3]]] += 1
        rep = c.rep
        k = len(rep)
        for size in range(1, k):
            for subset in itertools.combinations(rep, size):
                if size > 1 and not _connected(subset):
                    continue
                norm = _normalise(subset)
                key = memo.get(norm)
                if key is None:
                    key = memo[norm] = _class_key(norm, colored, perms)
                j = index.get((size, key))
                if j is None:
                    raise RuntimeError("subcluster class missing from the enumeration "
                                       f"(order {size}); enumeration and classification disagree")
                ys[j] += 1
        c.subclusters = dict(ys)

    # Deterministic ids: by order, then decreasing multiplicity, then certificate.
    order_idx = sorted(range(len(classes)),
                       key=lambda i: (classes[i].order, -classes[i].count, classes[i].key))
    new_of_old = {old: new for new, old in enumerate(order_idx)}
    out = [classes[i] for i in order_idx]
    for new, c in enumerate(out):
        c.cid = new + 1
        c.subclusters = {new_of_old[j] + 0: y for j, y in c.subclusters.items()}
    return ClusterSet(classes=out, colored=colored, perms=perms, site_clusters=site_clusters)


def struct_orbit(key: bytes) -> tuple:
    """Sublattices of an order-0 class key."""
    return tuple(key[1:])


# ----------------------------------------------------------------------------- output


def _fmt_frac(f: Fraction) -> str:
    return f"{float(f):.12g}"


def write_cluster_set(cs: ClusterSet, output_dir: str) -> list:
    """Write ``cluster_{id}_order_{order}.dat`` + ``subclusters_info.txt`` (the format the
    summation kernels and :func:`qed_nlce.hamiltonians.read_cluster_file` read). Vertex ids are
    ``4 * cell_index + b`` so that ``id % 4`` is the sublattice."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for c in cs.classes:
        sites = c.sites()
        cells = {}
        for s in sites:
            cells.setdefault(s[:3], len(cells))
        vid = {s: 4 * cells[s[:3]] + s[3] for s in sites}
        tets = [] if c.order == 0 else [[vid[s] for s in tet_sites(t)] for t in c.rep]
        edges = []
        for tv in tets:
            edges.extend(itertools.combinations(tv, 2))
        nodes = sorted(vid.values())
        node_to_idx = {v: i for i, v in enumerate(nodes)}
        path = os.path.join(output_dir, f"cluster_{c.cid}_order_{c.order}.dat")
        with open(path, "w") as f:
            f.write(f"# Cluster ID: {c.cid}\n")
            f.write(f"# Order (number of tetrahedra): {c.order}\n")
            f.write(f"# Multiplicity: {_fmt_frac(c.multiplicity)}\n")
            f.write(f"# Multiplicity fraction: {c.multiplicity.numerator}/{c.multiplicity.denominator}\n")
            f.write(f"# Number of vertices: {len(sites)}\n")
            f.write(f"# Number of edges: {len(edges)}\n")
            f.write(f"# Dedup: {'colored' if cs.colored else 'topology'}"
                    f" perms={','.join(''.join(map(str, p)) for p in cs.perms)}\n\n")
            f.write("# Vertices (index, x, y, z):\n")
            for s in sites:
                x, y, z = site_position(s)
                f.write(f"{vid[s]}, {x:.6f}, {y:.6f}, {z:.6f}\n")
            f.write("\n# Edges (vertex1, vertex2):\n")
            for u, v in edges:
                f.write(f"{u}, {v}\n")
            f.write("\n# Tetrahedra (vertex1, vertex2, vertex3, vertex4):\n")
            for tv in tets:
                f.write(", ".join(map(str, tv)) + "\n")
            f.write("\n# Adjacency Matrix:\n")
            A = np.zeros((len(nodes), len(nodes)), dtype=int)
            for u, v in edges:
                A[node_to_idx[u], node_to_idx[v]] = A[node_to_idx[v], node_to_idx[u]] = 1
            for row in A:
                f.write(" ".join(map(str, row)) + "\n")
            f.write("\n# Node Mapping (original_id: matrix_index):\n")
            for v in nodes:
                f.write(f"{v}: {node_to_idx[v]}\n")
        paths.append(path)

    with open(os.path.join(output_dir, "subclusters_info.txt"), "w") as f:
        f.write("# Subclusters information for each distinct cluster\n")
        f.write("# Format: Cluster_ID, Order, Subclusters[(ID, Y_cs), ...]\n")
        f.write("# Order 0 = single site; W(c) = P(c) - sum_s Y_cs W(s)\n\n")
        for c in cs.classes:
            f.write(f"Cluster {c.cid} (Order {c.order}):\n")
            if c.subclusters:
                items = sorted(c.subclusters.items(),
                               key=lambda kv: (cs.classes[kv[0]].order, cs.classes[kv[0]].cid))
                f.write("  Subclusters: " + ", ".join(f"({cs.classes[j].cid}, {y})" for j, y in items) + "\n")
            else:
                f.write("  No subclusters (single site)\n" if c.order == 0
                        else "  No subclusters\n")
            f.write("\n")
    return paths
