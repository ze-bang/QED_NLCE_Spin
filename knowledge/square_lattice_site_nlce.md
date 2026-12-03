# Square-lattice site expansion: published cluster counts

Source: B. Tang, E. Khatami, M. Rigol, "A short introduction to numerical linked-cluster expansions",
Comput. Phys. Commun. 184, 557-564 (2013), DOI 10.1016/j.cpc.2012.10.008, arXiv:1207.3366, Table 2 (p. 9 of the
arXiv version). Copied from the printed table.

Model and expansion: nearest-neighbour Hamiltonian on the square lattice (the paper's example is the
antiferromagnetic Heisenberg model H = J sum_<ij> S_i . S_j, J = 1, its Eq. 15), site expansion: the clusters of
order n are the connected sets of n sites, carrying every nearest-neighbour bond between their sites.

Columns:
- n: order (number of sites);
- connected: linked clusters per site in the infinite lattice (the sum of the lattice constants L(c) over the
  order; these are the fixed polyominoes of n cells);
- symmetry distinct: clusters not related by a point-group symmetry, per site;
- topological: topologically distinct clusters (equal adjacency matrices up to relabelling: equal Hamiltonians
  for any nearest-neighbour model with identical bonds).

| n | connected | symmetry distinct | topological |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 2 | 1 | 1 |
| 3 | 6 | 2 | 1 |
| 4 | 19 | 5 | 3 |
| 5 | 63 | 12 | 4 |
| 6 | 216 | 35 | 10 |
| 7 | 760 | 108 | 19 |
| 8 | 2725 | 369 | 51 |
| 9 | 9910 | 1285 | 112 |
| 10 | 36446 | 4655 | 300 |
| 11 | 135268 | 17073 | 746 |
| 12 | 505861 | 63600 | 2042 |
| 13 | 1903890 | 238591 | 5450 |
| 14 | 7204874 | 901971 | 15197 |
| 15 | 27394666 | 3426576 | 42192 |
| 16 | 104592937 | 13079255 | 119561 |
| 17 | 400795844 | 50107909 | 339594 |

How the code is checked against it: `qed-nlce --model` with the square-lattice Heisenberg file
(`qed_nlce.spinmodel.examples.square_heisenberg_document`) and `--expansion site` must give the "connected" column
as its embeddings per site (and as the sum of its lattice constants) and the "topological" column as its number of
distinct clusters: tests/test_spin_model_nlce.py::test_square_site_expansion_matches_published_table (orders 1-9)
and scripts/validate_spin_model_nlce.py (orders 1-12). The code deduplicates by the Hamiltonian, which for this
model is the adjacency matrix, so the topological column applies.

The paper prints no thermodynamic values in tables (its Figs. 4-6 show E, S and C per site by order); its Table 1
gives the same counts for a 16-site open 4 x 4 lattice, not the infinite lattice.
