"""The infinite lattice of a ``spin_model/1`` lattice-form file, as the NLCE needs it.

The file's own reader, the ``spin_model`` package, expands the lattice form on an open box of cells that is wide
enough for every term (the range of each bond type, neighbour shell and plaquette type). Every product of the
canonical Hamiltonian whose smallest site lies in the central cell is one *product template*; the infinite lattice
is all its translates. The same is done for the instances of each bond and plaquette type. No lattice geometry is
coded here: whatever the file describes (any unit cell in 1, 2 or 3 dimensions, any bonds, local frames, any
multi-site term) reaches the expansion through the reader.

A site of the infinite lattice is the tuple ``(n_0, ..., n_{d-1}, b)``: its cell's integer coordinates along the
primitive vectors, then its basis index. Translations shift the cell coordinates; the lexicographic order of sites
is translation invariant, so the order of the factors of a product survives every translation.

Expansions (the building blocks the clusters are made of):

* ``site``: clusters are connected sets of sites; a cluster carries every term whose sites all lie in it
  (the induced Hamiltonian). Sites are connected through the sites of any term or any declared bond or plaquette.
* ``bond``: clusters are connected sets of two-site bonds (every bond type the terms use, and every pair of sites
  joined by a term); order 0 is the single site. A term on three or more sites has no bond and is refused.
* one or more bond or plaquette type names (``up,down``): clusters are connected sets of their instances (sharing
  a site); a cluster carries every term whose sites lie inside one of its instances, and the site terms of its
  sites; order 0 is the single site. A term that lies inside no instance is refused with the reason.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["RefusedModel", "LatticeModel", "import_spin_model", "shift"]


class RefusedModel(ValueError):
    """The file asks for something this NLCE cannot do; the message says what and why."""


def import_spin_model():
    try:
        import spin_model
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "qed-nlce --model needs the spin_model package (the reference reader of the spin_model/1 model file) "
            "on PYTHONPATH") from exc
    return spin_model


def shift(site: tuple, t: tuple) -> tuple:
    """``site`` translated by the cell vector ``t``."""
    return tuple(a + b for a, b in zip(site[:-1], t)) + (site[-1],)


def _cell(site: tuple) -> tuple:
    return site[:-1]


def _anchored(sites) -> tuple:
    """(sorted sites, anchor = smallest site)."""
    s = sorted(set(sites))
    return tuple(s), s[0]


@dataclass
class LatticeModel:
    """The infinite lattice of one lattice-form file and one expansion (see the module docstring)."""

    doc: dict
    expansion: str
    dim: int
    nb: int
    box_radius: int
    constant_per_site: float
    coeff_scale: float
    #: b -> [(c, ((op, site), ...))]: canonical products whose smallest site is (0, ..., 0, b)
    products_by_b: dict
    #: name -> member count, and name -> [sorted site tuple anchored in the origin cell] for the groups used
    group_size: dict
    group_templates: dict
    #: unit templates (sorted site tuples, smallest site in the origin cell) and their neighbours [(tid, dcell)]
    units: list
    unit_names: list
    neighbours: list
    #: per unit template: the multi-site products it contains [(c, ops)] (unit expansions only)
    unit_products: list = field(default_factory=list)
    #: site expansion: hyperedge templates per anchor basis b (sites joined by a term or a declared group)
    hyper_by_b: dict = field(default_factory=dict)
    needs_hyper_check: bool = False
    has_site_clusters: bool = False
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_document(cls, doc: dict, expansion: str) -> "LatticeModel":
        """The infinite lattice of ``doc`` for ``expansion``. Everything this NLCE cannot do, including what the
        reference reader rejects (an invalid document, a non-Hermitian H), raises :class:`RefusedModel` with the
        reason: ``qed-nlce --model`` prints it, and ``--support`` gives the same sentence."""
        sm = import_spin_model()
        try:
            return cls._from_document(doc, expansion, sm)
        except sm.ModelError as exc:
            raise RefusedModel(str(exc)) from exc

    @classmethod
    def _from_document(cls, doc: dict, expansion: str, sm) -> "LatticeModel":
        if not isinstance(doc, dict) or doc.get("format") != sm.FORMAT:
            raise RefusedModel(f"not a {sm.FORMAT} document")
        if "lattice" not in doc:
            raise RefusedModel("the NLCE expands an infinite lattice, so the model file must be in the lattice form "
                               "(this one is in the explicit form: sites given by index)")
        lat = doc["lattice"]
        A = np.array(lat.get("vectors"), dtype=float)
        dim = int(A.shape[0])
        basis = lat.get("basis") or []
        nb = len(basis)
        for k, b in enumerate(basis):
            if sm.two_s(b.get("S", 0.5)) != 1:
                raise RefusedModel(f"basis site {k} has spin S = {b.get('S')}: this NLCE diagonalizes clusters with "
                                   "QED_Spin, which stores spin 1/2 only")
        # One small expansion validates the whole document and gives the radii of the neighbour shells.
        probe = sm.load(doc, cluster={"L": [1] * dim, "bc": "open"})
        shells = probe.geometry.get("shells", {})
        used = []
        for t in doc.get("terms", []):
            on = t.get("on")
            if on != "sites" and on not in used:
                used.append(on)
        exp_groups = []
        if expansion not in ("site", "bond"):
            exp_groups = [x.strip() for x in expansion.split(",") if x.strip()]
            if not exp_groups:
                raise RefusedModel(f"--expansion {expansion!r}: give 'site', 'bond' or bond/plaquette type names")
            known = set(doc.get("bonds") or {}) | set(doc.get("plaquettes") or {})
            bad = [g for g in exp_groups if g not in known]
            if bad:
                raise RefusedModel(f"--expansion: {bad} are not bond or plaquette types of this file "
                                   f"(it has {sorted(known)}); or use 'site' or 'bond'")
        groups = list(dict.fromkeys(used + exp_groups))

        # Box radius (in cells) that holds every instance of every group around the central cell.
        pos = [np.array(b["pos"], dtype=float) for b in basis]
        span = max(float(np.linalg.norm(p - q)) for p in pos for q in pos)
        smin = float(np.linalg.svd(A, compute_uv=False).min())
        R = 1
        sizes = {}
        for g in groups:
            if g in (doc.get("bonds") or {}):
                bd = doc["bonds"][g]
                sizes[g] = 2
                if "pairs" in bd:
                    R = max([R] + [abs(int(x)) for p in bd["pairs"] for x in p[2]])
                else:
                    r = float(shells[g]["radius"]) if g in shells else None
                    if r is None:
                        raise RefusedModel(f"bond type {g!r}: no shell radius from the reader")
                    R = max(R, int(math.ceil((r + span) / smin - 1e-9)))
            else:
                mem = doc["plaquettes"][g]
                sizes[g] = len(mem)
                for k in range(dim):
                    xs = [int(m[1][k]) for m in mem]
                    R = max(R, max(xs) - min(xs))
        L = 2 * R + 1
        box = {"L": [L] * dim, "bc": "open"}

        def site_of(s: int) -> tuple:
            cell, b = divmod(int(s), nb)
            n = np.unravel_index(cell, [L] * dim)
            return tuple(int(x) - R for x in n) + (b,)

        origin = (0,) * dim
        model = sm.load(doc, cluster=box)
        sm.check(model)                               # Hermiticity: refused with the products at fault
        terms, _ = model.canonical()
        products_by_b = {b: [] for b in range(nb)}
        scale = 0.0
        for c, ops in terms:
            sites = [site_of(s) for _, s in ops]
            anchor = min(sites)
            if _cell(anchor) != origin:
                continue
            products_by_b[anchor[-1]].append((complex(c), tuple((o, x) for (o, _), x in zip(ops, sites))))
            scale = max(scale, abs(c))
        c0 = sm.core.parse_c(doc.get("constant", 0.0), "constant")
        if abs(c0.imag) > 1e-12 * max(1.0, abs(c0)):
            raise RefusedModel("the constant energy shift is complex")

        # Instances of every group (bond and plaquette types), anchored in the origin cell.
        group_templates = {}
        for g in groups:
            dummy = {"format": sm.FORMAT, "lattice": lat, "cluster": box,
                     "terms": [{"on": g, "ops": [["Sz", k] for k in range(sizes[g])], "c": 1.0}]}
            if doc.get("bonds"):
                dummy["bonds"] = doc["bonds"]
            if doc.get("plaquettes"):
                dummy["plaquettes"] = doc["plaquettes"]
            gm = sm.load(dummy)
            tpls = set()
            for _, ops in gm.canonical()[0]:
                s, anchor = _anchored(site_of(x) for _, x in ops)
                if _cell(anchor) == origin:
                    tpls.add(s)
            group_templates[g] = sorted(tpls)

        multi = [(b, c, ops) for b in range(nb) for c, ops in products_by_b[b]
                 if len({x for _, x in ops}) > 1]

        def groups_containing(sites) -> list:
            """Names of the used groups with an instance holding ``sites`` (for refusal messages)."""
            sites = set(sites)
            out = []
            for g in used:
                for tpl in group_templates.get(g, []):
                    for y in tpl:
                        for x in sites:
                            if x[-1] == y[-1]:
                                t = tuple(a - b for a, b in zip(_cell(x), _cell(y)))
                                if sites <= {shift(z, t) for z in tpl}:
                                    out.append(g)
                                    break
                        if g in out:
                            break
                    if g in out:
                        break
            return out or ["(no declared group)"]

        def describe(c, ops) -> str:
            return f"{c.real:+.6g}{c.imag:+.6g}i " + " ".join(f"{o}{x}" for o, x in ops)

        self = cls(doc=doc, expansion=expansion, dim=dim, nb=nb, box_radius=R,
                   constant_per_site=float(c0.real) / nb, coeff_scale=scale or 1.0,
                   products_by_b=products_by_b, group_size=sizes, group_templates=group_templates,
                   units=[], unit_names=[], neighbours=[])

        if expansion == "site":
            hyper = set()
            for _, _, ops in multi:
                hyper.add(_anchored(x for _, x in ops)[0])
            for g in used:
                if sizes[g] >= 2:
                    hyper.update(group_templates[g])
            hyper_by_b = {b: [] for b in range(nb)}
            for h in hyper:
                hyper_by_b[h[0][-1]].append(h)
            self.hyper_by_b = hyper_by_b
            self.needs_hyper_check = any(len(h) > 2 for h in hyper)
            self.units = [((0,) * dim + (b,),) for b in range(nb)]
            self.unit_names = [f"site{b}" for b in range(nb)]
            nbrs = []
            for b in range(nb):
                out = set()
                for h in hyper:
                    for y in h:
                        if y[-1] != b:
                            continue
                        t = tuple(-v for v in _cell(y))
                        for z in h:
                            z2 = shift(z, t)
                            if z2 != (0,) * dim + (b,):
                                out.add((z2[-1], _cell(z2)))
                nbrs.append(sorted(out))
            self.neighbours = nbrs
        else:
            self.has_site_clusters = True
            if expansion == "bond":
                big = [(c, ops) for _, c, ops in multi if len({x for _, x in ops}) > 2]
                if big:
                    c, ops = big[0]
                    sites = sorted({x for _, x in ops})
                    raise RefusedModel(
                        f"the bond expansion cannot place a term on {len(sites)} sites: {len(big)} such products "
                        f"(from {', '.join(groups_containing(sites))}), e.g. {describe(c, ops)}. Use --expansion site, "
                        "or a plaquette type that contains them")
                tpls = set()
                for g in used:
                    if sizes[g] == 2:
                        tpls.update(group_templates[g])
                for _, _, ops in multi:
                    tpls.add(_anchored(x for _, x in ops)[0])
                self.units = sorted(tpls)
                self.unit_names = ["bond"] * len(self.units)
            else:
                units, names = [], []
                for g in exp_groups:
                    for tpl in group_templates[g]:
                        if tpl not in units:
                            units.append(tpl)
                            names.append(g)
                if not units:
                    raise RefusedModel(f"--expansion {expansion}: no instances")
                self.units, self.unit_names = units, names
            # neighbours: unit instances that share a site
            index = {}
            for tid, tpl in enumerate(self.units):
                for y in tpl:
                    index.setdefault(y[-1], []).append((tid, y))
            nbrs = []
            for tid, tpl in enumerate(self.units):
                out = set()
                for x in tpl:
                    for tid2, y in index[x[-1]]:
                        t = tuple(a - b for a, b in zip(_cell(x), _cell(y)))
                        if (tid2, t) != (tid, (0,) * dim):
                            out.add((tid2, t))
                nbrs.append(sorted(out))
            self.neighbours = nbrs
            # every multi-site product must lie inside one unit instance
            refused = []
            for b, c, ops in multi:
                sites = {x for _, x in ops}
                x0 = (0,) * dim + (b,)
                ok = False
                for tid2, y in index.get(b, []):
                    t = tuple(-v for v in _cell(y))
                    if sites <= {shift(z, t) for z in self.units[tid2]}:
                        ok = True
                        break
                if not ok:
                    refused.append((c, ops, sorted(sites), x0))
            if refused:
                c, ops, sites, _ = refused[0]
                gs = sorted({g for _, _, s, _ in refused for g in groups_containing(s)})
                dist = float(np.linalg.norm((np.array(_cell(sites[-1])) @ A + pos[sites[-1][-1]])
                                            - (np.array(_cell(sites[0])) @ A + pos[sites[0][-1]])))
                raise RefusedModel(
                    f"the {expansion} expansion cannot place {len(refused)} term product(s) per unit cell: terms on "
                    f"{', '.join(gs)} join sites that lie in no '{expansion}' instance (e.g. {describe(c, ops)}, "
                    f"sites {dist:.4g} apart). Use --expansion site"
                    + (" or bond" if all(len(s) == 2 for _, _, s, _ in refused) else "")
                    + ", or add a plaquette type that contains them")
            # products inside each unit template
            up = []
            for tpl in self.units:
                tset = set(tpl)
                found = {}
                for x in tpl:
                    for c, ops in products_by_b[x[-1]]:
                        ops2 = tuple((o, shift(y, _cell(x))) for o, y in ops)
                        if len({y for _, y in ops2}) > 1 and {y for _, y in ops2} <= tset:
                            found[ops2] = c
                up.append([(c, ops) for ops, c in found.items()])
            self.unit_products = up

        self.info = {
            "name": str(doc.get("name", "")),
            "energy_unit": str(doc.get("energy_unit", "")),
            "dim": dim, "n_basis": nb, "box_radius_cells": R,
            "groups_used": used, "expansion_units": len(self.units),
            "products_per_cell": sum(len(v) for v in products_by_b.values()),
            "document_sha256": hashlib.sha256(
                json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "spin_model_version": getattr(sm, "__version__", "unknown"),
            "spin_model_commit": sm.commit() if hasattr(sm, "commit") else "unknown",
        }
        try:
            self.info["model_hash_default_cluster"] = sm.load(doc).hash
        except Exception as exc:  # the file's own cluster may be unusable (e.g. too small); not needed here
            self.info["model_hash_default_cluster"] = f"unavailable: {exc}"
        return self

    # ------------------------------------------------------------------------------------------ clusters
    def unit_sites(self, unit) -> tuple:
        tid, cell = unit
        return tuple(shift(x, cell) for x in self.units[tid])

    def cluster_sites(self, units) -> list:
        out = set()
        for u in units:
            out.update(self.unit_sites(u))
        return sorted(out)

    def is_connected(self, units) -> bool:
        """Site expansion with terms on three or more sites: the sites are connected through the hyperedges that
        lie wholly inside the set (always True for the other expansions)."""
        if not self.needs_hyper_check:
            return True
        sites = self.cluster_sites(units)
        sset = set(sites)
        parent = {x: x for x in sites}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x in sites:
            for h in self.hyper_by_b[x[-1]]:
                hs = [shift(y, _cell(x)) for y in h]
                if all(y in sset for y in hs):
                    r = find(hs[0])
                    for y in hs[1:]:
                        parent[find(y)] = r
        return len({find(x) for x in sites}) == 1

    def cluster_products(self, units) -> tuple:
        """(sites, products): the cluster's sites (sorted) and its Hamiltonian as [(c, ((op, i), ...))] with i the
        index of the site in ``sites``. Site expansion: every product inside the site set. Unit expansions: the
        products inside one of the cluster's units, and every single-site product of its sites."""
        sites = self.cluster_sites(units)
        idx = {x: i for i, x in enumerate(sites)}
        found = {}
        for x in sites:
            for c, ops in self.products_by_b[x[-1]]:
                ops2 = tuple((o, shift(y, _cell(x))) for o, y in ops)
                n = len({y for _, y in ops2})
                if self.expansion == "site":
                    if all(y in idx for _, y in ops2):
                        found[ops2] = c
                elif n == 1:
                    found[ops2] = c
        if self.expansion != "site":
            for tid, cell in units:
                for c, ops in self.unit_products[tid]:
                    found[tuple((o, shift(y, cell)) for o, y in ops)] = c
        prods = [(c, tuple((o, idx[y]) for o, y in ops)) for ops, c in found.items()]
        prods.sort(key=lambda p: ([i for _, i in p[1]], [o for o, _ in p[1]]))
        return sites, prods

    def site_cluster_products(self, b: int) -> list:
        """The single-site products of basis site b (the order-0 cluster), with site index 0."""
        out = []
        for c, ops in self.products_by_b[b]:
            if len({y for _, y in ops}) == 1:
                out.append((c, tuple((o, 0) for o, _ in ops)))
        return out
