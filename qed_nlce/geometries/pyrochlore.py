"""Pyrochlore-lattice NLCE geometry (tetrahedron expansion).

* Cluster generation: ``qed_nlce/prep/generate_pyrochlore_clusters.py`` (enumeration of
  tetrahedron clusters on the infinite lattice, order-0 single-site clusters, deduplication
  chosen from the Hamiltonian -- see :func:`Pyrochlore.dedup_plan`).
* Hamiltonian / observables: :mod:`qed_nlce.hamiltonians.pyrochlore`.

Order = number of tetrahedra; order 0 = single sites.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import subprocess
import sys

from ..core import Geometry, register_geometry
from ..ed.disorder import (RTF_DISTS, RTF_PHASES, cluster_rtf_spec, make_rtf_spec,
                           write_disorder_spec)
from ..ed.io import write_operator, write_site_info
from ..hamiltonians import build_pyrochlore_operator, read_cluster_file
from ..hamiltonians.pyrochlore import (BOND_CLASS_KEYS, PYROCHLORE_OBSERVABLES,
                                       build_pyrochlore_observables, dedup_plan)
from . import _paths

OBSERVABLE_SUBDIR = "observables"


def parse_observables(text) -> list:
    if not text:
        return []
    if isinstance(text, (list, tuple)):
        items = [str(x) for x in text]
    else:
        items = [x.strip() for x in str(text).split(",")]
    out = []
    for x in items:
        if not x:
            continue
        if x == "bond_classes":
            out.extend(k for k in BOND_CLASS_KEYS if k not in out)
            continue
        if x not in PYROCHLORE_OBSERVABLES:
            raise ValueError(f"unknown observable {x!r}; known: {PYROCHLORE_OBSERVABLES} or 'bond_classes'")
        if x not in out:
            out.append(x)
    return out


@register_geometry
class Pyrochlore(Geometry):
    name = "pyrochlore"
    description = "Pyrochlore lattice; non-Kramers / XYZ exchange + Zeeman (+ bond classes, Q field)."

    default_temp_min = 0.001
    default_temp_max = 20.0
    default_temp_bins = 100
    default_min_order = 0
    default_max_order = 4

    cluster_dir_prefix = "clusters_order_"
    cluster_info_subdir = "cluster_info_order_{order}"

    # ------------------------------------------------------------ args

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        g = parser.add_argument_group("pyrochlore model parameters")
        g.add_argument("--Jxx", type=float, default=1.0, help="Jxx coupling (Kelvin)")
        g.add_argument("--Jyy", type=float, default=1.0, help="Jyy coupling (Kelvin)")
        g.add_argument("--Jzz", type=float, default=1.0, help="Jzz coupling (Kelvin)")
        g.add_argument("--h", type=float, default=0.0,
                       help="Zeeman field h = g_z mu_B B in the energy unit of the couplings "
                            "(Kelvin): term -h sum_i (n.z_i) S^z_i")
        g.add_argument(
            "--field_dir", type=float, nargs=3,
            default=[1 / math.sqrt(3)] * 3,
            help="Field direction (x, y, z), normalised internally; default [111]",
        )
        g.add_argument(
            "--random_field_width", type=float, default=0.0,
            help="Retired (never implemented); use --rtf_dist and --rtf_width",
        )
        for key in BOND_CLASS_KEYS:
            g.add_argument(
                f"--dJ_{key}", type=float, default=0.0,
                help=f"Increment of J{key.split('_')[0]} on {key.split('_')[1]} bonds "
                     "(apex: bonds to sublattice 0; kag: bonds among 1, 2, 3)",
            )
        g.add_argument(
            "--hQ", type=float, default=0.0,
            help="Field conjugate to the trigonal quadrupole, term -hQ*Q with "
                 "Q = (2Sx1-Sx2-Sx3)/sqrt3 - (Sy2-Sy3) (NLCE/QED_Spin phase convention)",
        )
        g.add_argument(
            "--dipole_octupole", action="store_true",
            help="Use the dipole-octupole (Kramers) bond structure: drop the "
                 "non-Kramers gamma_ij phase from the J^{+-+-} term, leaving a "
                 "uniform real XYZ model. Required for Ce2Zr2O7 / Ce2Hf2O7; the "
                 "default (non-Kramers, gamma_ij) is wrong for those materials.",
        )
        g.add_argument(
            "--observables", type=str, default="",
            help="Comma-separated extensive observables summed by the NLCE alongside E, C, S, F: "
                 f"{', '.join(PYROCHLORE_OBSERVABLES)} (or 'bond_classes' for all six dH/dJ). "
                 "magnetization = sum_i (n.z_i) S^z_i = -dH/dh; bond classes = dH/dJ (= dF/dJ).",
        )
        r = parser.add_argument_group(
            "pyrochlore random transverse field",
            "Quenched site term -Delta_i (cos phi_i S^x_i + sin phi_i S^y_i) in the local frames, "
            "Delta_i >= 0 independent on every site (the full doublet splitting, Kelvin), "
            "averaged over --rtf_samples realizations cluster by cluster before the NLCE "
            "subtraction; standard errors are propagated to the sums. Off unless --rtf_dist is "
            "given. Clusters keep no symmetry: dense ED per realization, practical to order 4.")
        r.add_argument("--rtf_dist", type=str, default=None, choices=RTF_DISTS,
                       help="Distribution of Delta: half_lorentzian 2W/[pi(D^2+W^2)] (needs "
                            "--rtf_cutoff); gaussian (centre --rtf_center >= 0, sd W, D >= 0); "
                            "lognormal (median --rtf_center, sd of ln D = W); delta "
                            "(D = --rtf_center on every site)")
        r.add_argument("--rtf_width", type=float, default=0.0,
                       help="Width W (Kelvin; dimensionless for lognormal; 0 for delta)")
        r.add_argument("--rtf_center", type=float, default=0.0,
                       help="Centre: gaussian mean, lognormal median, delta value (Kelvin)")
        r.add_argument("--rtf_cutoff", type=float, default=math.inf,
                       help="Largest Delta (Kelvin); the distribution is renormalised on "
                            "[0, cutoff] (default: none)")
        r.add_argument("--rtf_phase", type=str, default="random", choices=RTF_PHASES,
                       help="phi_i uniform on [0, 2pi) (random, default) or 0 (fixed: a pure S^x "
                            "term). With Jxx = Jyy = 0 the phase drops out of the spectrum and of "
                            "every S^z observable, and fixed is faster (real matrices).")
        r.add_argument("--rtf_samples", type=int, default=100,
                       help="Realizations per cluster (default 100)")
        r.add_argument("--seed", type=int, default=1,
                       help="Seed of the realizations (default 1). Each cluster draws from its own "
                            "stream (seed, order, cluster id); the same seed gives the same "
                            "realizations at every field and coupling.")
        g.add_argument(
            "--no_site_clusters", action="store_true",
            help="Legacy expansion without the order-0 single-site clusters (its order-1 sum "
                 "counts every site term twice). Not recommended.",
        )
        g.add_argument(
            "--no_symmetry_merge", action="store_true",
            help="Do not merge clusters related by sublattice permutations that are symmetries of "
                 "the Hamiltonian (larger cluster set, same result).",
        )
        g.add_argument(
            "--visualize_clusters", action="store_true",
            help="Render a PNG per cluster during generation (slow at high order).",
        )

    def finalize_args(self, args: argparse.Namespace) -> None:
        # Canonical observable list ('bond_classes' expanded, validated) shared by the ED and
        # summation steps.
        args.observables = ",".join(parse_observables(getattr(args, "observables", "")))
        if getattr(args, "random_field_width", 0.0):
            raise ValueError("--random_field_width is retired (it was never implemented); "
                             "use --rtf_dist and --rtf_width")
        if getattr(args, "rtf_dist", None) is None and (
                getattr(args, "rtf_width", 0.0) or getattr(args, "rtf_center", 0.0)
                or math.isfinite(getattr(args, "rtf_cutoff", math.inf))
                or getattr(args, "rtf_phase", "random") != "random"
                or getattr(args, "rtf_samples", 100) != 100):
            raise ValueError("--rtf_width/--rtf_center/--rtf_cutoff/--rtf_phase/--rtf_samples "
                             "need --rtf_dist")
        self.rtf_spec(args)                     # validate

    @staticmethod
    def rtf_spec(args: argparse.Namespace):
        """The random transverse field of this run (dict), or None when there is none."""
        return make_rtf_spec(getattr(args, "rtf_dist", None),
                             width=getattr(args, "rtf_width", 0.0),
                             center=getattr(args, "rtf_center", 0.0),
                             cutoff=getattr(args, "rtf_cutoff", math.inf),
                             phase=getattr(args, "rtf_phase", "random"),
                             samples=getattr(args, "rtf_samples", 100),
                             seed=getattr(args, "seed", 1))

    # ------------------------------------------------------ cluster gen

    @staticmethod
    def model_params(args: argparse.Namespace) -> dict:
        return dict(
            Jxx=float(args.Jxx), Jyy=float(args.Jyy), Jzz=float(args.Jzz),
            h=float(getattr(args, "h", 0.0) or 0.0),
            field_dir=tuple(getattr(args, "field_dir", (1, 1, 1))),
            dipole_octupole=bool(getattr(args, "dipole_octupole", False)),
            dJ={k: float(getattr(args, f"dJ_{k}", 0.0) or 0.0) for k in BOND_CLASS_KEYS},
            hQ=float(getattr(args, "hQ", 0.0) or 0.0),
        )

    @classmethod
    def dedup_plan(cls, args: argparse.Namespace) -> tuple:
        """("topology", []) or ("colored", perms): see qed_nlce.hamiltonians.pyrochlore.dedup_plan.
        Topology-only deduplication is exact only when no term depends on sublattice labels
        (XXZ in zero field); Jpmpm != 0, a field, bond-class terms, the Q field and every
        sublattice-dependent observable need sublattice colours.

        A random transverse field with a random phase is invariant in distribution under every
        global rotation about the local z axes and under complex conjugation, so it adds no
        constraint. With a fixed phase every site carries -Delta_i S^x_i with independent
        identically distributed Delta_i: the disorder average keeps exactly the sublattice
        maps that keep a uniform S^x term, checked with one on every site."""
        params = cls.model_params(args)
        rtf = cls.rtf_spec(args)
        if rtf is not None and rtf["phase"] == "fixed":
            params["h_transverse"] = 1.0
        mode, perms = dedup_plan(params, parse_observables(getattr(args, "observables", "")))
        if mode == "colored" and getattr(args, "no_symmetry_merge", False):
            perms = [(0, 1, 2, 3)]
        return mode, perms

    @classmethod
    def needs_sublattice_coloring(cls, args: argparse.Namespace) -> bool:
        return cls.dedup_plan(args)[0] == "colored"

    def generation_signature(self, args: argparse.Namespace) -> dict:
        """Everything that determines the cluster set (for the resumable-generation marker)."""
        mode, perms = self.dedup_plan(args)
        return {
            "generator": "pyrochlore-infinite-v2",
            "dedup": mode,
            "perms": sorted("".join(map(str, p)) for p in perms),
            "site_clusters": not bool(getattr(args, "no_site_clusters", False)),
        }

    def generate_clusters(
        self, args: argparse.Namespace, order: int, cluster_dir: str
    ) -> bool:
        mode, perms = self.dedup_plan(args)
        cmd = [
            sys.executable,
            _paths.PYROCHLORE_GENERATOR,
            f"--max_order={order}",
            f"--output_dir={cluster_dir}",
        ]
        if getattr(args, "visualize_clusters", False):
            cmd.append("--visualize")
        if mode == "colored":
            cmd.append("--color_sublattice")
            if perms:
                cmd.append("--sublattice_perms=" + ",".join("".join(map(str, p)) for p in perms))
        if getattr(args, "no_site_clusters", False):
            cmd.append("--no_site_clusters")
        logging.info("Cluster deduplication: %s%s", mode,
                     f" modulo {len(perms)} sublattice permutation(s)" if mode == "colored" else "")
        logging.info("Running: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
            return True
        except subprocess.CalledProcessError as e:
            logging.error("Pyrochlore cluster generation failed: %s", e)
            return False

    # ------------------------------------------------------- ham prep

    def prepare_hamiltonian(
        self,
        args: argparse.Namespace,
        cluster_id: int,
        order: int,
        cluster_file_path: str,
        ham_subdir: str,
    ) -> bool:
        try:
            cluster = read_cluster_file(cluster_file_path)
            p = self.model_params(args)
            op = build_pyrochlore_operator(cluster, **p)
            write_operator(op, ham_subdir)
            write_site_info(ham_subdir, cluster_id, order, cluster.n_sites)
            # The random transverse field is not in the cluster files: the ED step draws the
            # cluster's realizations from this description (none: remove a stale one).
            rtf = self.rtf_spec(args)
            write_disorder_spec(ham_subdir, None if rtf is None
                                else cluster_rtf_spec(rtf, order, cluster_id))
            obs = parse_observables(getattr(args, "observables", ""))
            obs_root = os.path.join(ham_subdir, OBSERVABLE_SUBDIR)
            if obs:
                ops = build_pyrochlore_observables(cluster, obs, field_dir=p["field_dir"],
                                                   dipole_octupole=p["dipole_octupole"])
                for name, o in ops.items():
                    write_operator(o, os.path.join(obs_root, name))
            elif os.path.isdir(obs_root):
                import shutil
                shutil.rmtree(obs_root)
            return True
        except Exception as e:
            logging.error(
                "Hamiltonian build failed for pyrochlore cluster %d: %s",
                cluster_id, e, exc_info=True,
            )
            return False
