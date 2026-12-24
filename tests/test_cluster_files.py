"""The files both cluster generators write, byte for byte: one stored SHA-256 per way of merging clusters.

A generator writes one file per distinct cluster (sites, bonds, lattice constant) and the table of subclusters; the
Hamiltonians and the sum are made from these files alone. A wrong lattice constant or subcluster count is a wrong
result, and the order in which bonds are written decides the last digits of a run. So any changed byte fails here.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter

import pytest

pytest.importorskip("networkx")
pytest.importorskip("pynauty")

import qed_nlce.geometries  # noqa: E402,F401  (registers the lattices)
from qed_nlce.core import get_geometry  # noqa: E402
from qed_nlce.results import cluster_dir_files  # noqa: E402

FIELD_111 = ["--Jxx=0.3", "--Jyy=0.3", "--h=0.4"]

# name: (geometry, highest order, options, clusters of order 0, 1, 2, ..., SHA-256 of all files)
MODES = {
    # XXZ couplings without a field: clusters with the same graph of tetrahedra are one
    "pyrochlore by graph": (
        "pyrochlore", 5, ["--Jxx=0.3", "--Jyy=0.3"], [1, 1, 1, 1, 2, 3],
        "a20fef580e8c9da2f9b68bfd92e2bf912ae472c21dac0671b3d12b00814b1eb3"),
    # in a [111] field the sublattice of every shared site counts, up to exchanges of the three equivalent ones
    "pyrochlore by sublattice, equivalent ones exchanged": (
        "pyrochlore", 5, FIELD_111, [2, 1, 2, 2, 8, 19],
        "bd6342440ca39a08f564d3004b3a03564b3db394afa627006d00749532634e95"),
    "pyrochlore by sublattice": (
        "pyrochlore", 5, [*FIELD_111, "--no_symmetry_merge"], [4, 1, 4, 6, 28, 91],
        "7ef5a84f566680c394075b5a3d02908d35af3f7ebbd4be2b1e95b3103da9fd35"),
    # XXZ couplings: clusters with the same graph of sites are one
    "triangular by graph": (
        "triangular_triangle", 6, [], [1, 1, 1, 3, 5, 12, 35],
        "58352387931af6f96bc7ea52545cbe2a4133a860917a9fbc78a3da68bcbd4c01"),
    # couplings that depend on the bond direction: every bond's direction counts, up to exchanges of the three
    "triangular by bond direction": (
        "triangular_triangle", 6, ["--model=anisotropic", "--Jzz=1", "--Jpm=0.2", "--Jpmpm=0.1", "--Jzpm=0.1"],
        [1, 1, 1, 4, 10, 36, 146],
        "5d903d5debd4b9ab6c4a863ea49d10f5b387fc47b43713569526287775b57400"),
}


@pytest.mark.parametrize("name", MODES)
def test_generated_files_are_unchanged(name, tmp_path):
    lattice, max_order, options, clusters, stored = MODES[name]
    geometry = get_geometry(lattice)
    parser = argparse.ArgumentParser()
    geometry.add_arguments(parser)
    folder = geometry.cluster_info_path(str(tmp_path), max_order)
    assert geometry.generate_clusters(parser.parse_args(options), max_order,
                                      str(tmp_path / f"{geometry.cluster_dir_prefix}{max_order}"))
    files = cluster_dir_files(folder)
    orders = Counter(int(m[1]) for m in (re.fullmatch(r"cluster_\d+_order_(\d+)\.dat", n) for n, _ in files) if m)
    assert [orders[k] for k in range(max_order + 1)] == clusters
    digest = hashlib.sha256()
    for file_name, text in files:
        digest.update(f"{file_name}\n{text}".encode())
    assert digest.hexdigest() == stored, (
        f"the {len(files)} files in {folder} differ from the stored ones. Compare them (diff -r) with the files that "
        "the last passing commit writes. If the change is wanted, compare the numbers of a run as well, then store the "
        "new hash here.")
