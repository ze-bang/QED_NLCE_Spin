"""Pyrochlore-lattice NLCE geometry.

Wraps two existing scripts:

* ``qed_nlce/prep/generate_pyrochlore_clusters.py`` for cluster
  generation (orbits of tetrahedra),
* ``python/edlib/helper_cluster.py`` for per-cluster Hamiltonian
  preparation (XYZ + Zeeman + optional random transverse field).

Order = number of *tetrahedra* (the natural pyrochlore expansion unit).
"""

from __future__ import annotations

import argparse
import logging
import math
import subprocess
import sys

from ..core import Geometry, register_geometry
from ..ed.io import write_operator, write_site_info
from ..hamiltonians import build_pyrochlore_operator, read_cluster_file
from . import _paths


@register_geometry
class Pyrochlore(Geometry):
    name = "pyrochlore"
    description = "Pyrochlore lattice; XYZ + Zeeman + optional random transverse field."

    default_temp_min = 0.001
    default_temp_max = 20.0
    default_temp_bins = 100
    default_min_order = 1
    default_max_order = 4

    cluster_dir_prefix = "clusters_order_"
    cluster_info_subdir = "cluster_info_order_{order}"

    # ------------------------------------------------------------ args

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        g = parser.add_argument_group("pyrochlore model parameters")
        g.add_argument("--Jxx", type=float, default=1.0, help="Jxx coupling (Kelvin)")
        g.add_argument("--Jyy", type=float, default=1.0, help="Jyy coupling (Kelvin)")
        g.add_argument("--Jzz", type=float, default=1.0, help="Jzz coupling (Kelvin)")
        g.add_argument("--h", type=float, default=0.0, help="Magnetic field strength (Kelvin)")
        g.add_argument(
            "--field_dir", type=float, nargs=3,
            default=[1 / math.sqrt(3)] * 3,
            help="Field direction (x, y, z); default is the [111] body diagonal",
        )
        g.add_argument(
            "--random_field_width", type=float, default=0.0,
            help="Width of the random transverse field (default 0)",
        )
        for key in ("zz_apex", "zz_kag", "pm_apex", "pm_kag", "pmpm_apex", "pmpm_kag"):
            g.add_argument(
                f"--dJ_{key}", type=float, default=0.0,
                help=f"Increment of J{key.split('_')[0]} on {key.split('_')[1]} bonds "
                     "(apex: bonds to sublattice 0; kag: bonds among 1, 2, 3); for derivatives of F",
            )
        g.add_argument(
            "--hQ", type=float, default=0.0,
            help="Field conjugate to the trigonal quadrupole Q = (2Sx1-Sx2-Sx3)/sqrt3 + (Sy2-Sy3), term -hQ*Q",
        )
        g.add_argument(
            "--dipole_octupole", action="store_true",
            help="Use the dipole-octupole (Kramers) bond structure: drop the "
                 "non-Kramers gamma_ij phase from the J^{+-+-} term, leaving a "
                 "uniform real XYZ model. Required for Ce2Zr2O7 / Ce2Hf2O7; the "
                 "default (non-Kramers, gamma_ij) is wrong for those materials.",
        )

    # ------------------------------------------------------ cluster gen

    @staticmethod
    def needs_sublattice_coloring(args: argparse.Namespace) -> bool:
        """Sites are inequivalent (field, bond-class increments, Q field): deduplicate with sublattice colours."""
        keys = ("zz_apex", "zz_kag", "pm_apex", "pm_kag", "pmpm_apex", "pmpm_kag")
        return bool(getattr(args, "h", 0.0) or getattr(args, "hQ", 0.0)
                    or any(getattr(args, f"dJ_{k}", 0.0) for k in keys))

    def generate_clusters(
        self, args: argparse.Namespace, order: int, cluster_dir: str
    ) -> bool:
        cmd = [
            sys.executable,
            _paths.PYROCHLORE_GENERATOR,
            f"--max_order={order}",
            f"--output_dir={cluster_dir}",
            "--visualize",
        ]
        if self.needs_sublattice_coloring(args):
            cmd.append("--color_sublattice")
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
            op = build_pyrochlore_operator(
                cluster,
                Jxx=args.Jxx,
                Jyy=args.Jyy,
                Jzz=args.Jzz,
                h=args.h,
                field_dir=tuple(args.field_dir),
                dipole_octupole=getattr(args, "dipole_octupole", False),
                dJ={k: getattr(args, f"dJ_{k}", 0.0)
                    for k in ("zz_apex", "zz_kag", "pm_apex", "pm_kag", "pmpm_apex", "pmpm_kag")},
                hQ=getattr(args, "hQ", 0.0),
            )
            write_operator(op, ham_subdir)
            write_site_info(ham_subdir, cluster_id, order, cluster.n_sites)
            return True
        except Exception as e:
            logging.error(
                "Hamiltonian build failed for pyrochlore cluster %d: %s",
                cluster_id, e, exc_info=True,
            )
            return False
