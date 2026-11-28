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
            help="Width of the random transverse field (default 0; not supported)",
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
        sublattice-dependent observable need sublattice colours."""
        mode, perms = dedup_plan(cls.model_params(args), parse_observables(getattr(args, "observables", "")))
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
        if getattr(args, "random_field_width", 0.0):
            raise NotImplementedError(
                "random_field_width is not supported by the self-contained "
                "dense core; run with --random_field_width 0."
            )
        try:
            cluster = read_cluster_file(cluster_file_path)
            p = self.model_params(args)
            op = build_pyrochlore_operator(cluster, **p)
            write_operator(op, ham_subdir)
            write_site_info(ham_subdir, cluster_id, order, cluster.n_sites)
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
