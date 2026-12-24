# Small cluster trees with all energy levels (order 3, both lattices)

Input and expected output of the two summation programs, so that their tables can be compared without a
diagonalization (`tests/test_series_methods.py`). Made with QED_NLCE_Spin 1.2.0 and QED_Spin 0.8.0:

- `pyrochlore/`: `qed-nlce --geometry pyrochlore --max_order 3 --Jxx 0.3 --Jyy 0.3 --Jzz 1 --thermo --device cpu`;
  4 clusters with 1, 4, 7 and 10 sites
- `triangular/`: `qed-nlce --geometry triangular_triangle --max_order 3 --J1 1 --J2 0 --Jz_ratio 0.8 --h 0.3 --thermo
  --device cpu`; 6 clusters with 1, 3, 5, 7, 7 and 6 sites

In each folder:

- `clusters/`: the files the cluster generator wrote.
- `levels/cluster_<id>_order_<n>/output/eigenvalues.txt`: every energy level of that cluster, ascending, in units of
  the couplings.
- `tables/`: what the summation program writes for the two folders above, at 9 temperatures from 0.2 to 20:
  `python -m qed_nlce.run.NLC_sum --cluster_dir=pyrochlore/clusters --eigenvalue_dir=pyrochlore/levels
  --output_dir=<folder> --temp_min=0.2 --temp_max=20 --temp_bins=9`, and `qed_nlce.run.NLC_sum_triangular` with the
  same options. Of the triangular tables only the sums by order are kept, which depend on no series method.

Checked when they were made: the levels against a brute-force diagonalization (`tests/oracle/dense.py` without
symmetries; largest difference 3e-14), and the sums by order against a separate sum in extended precision (largest
difference 1e-12, for the specific heat of the triangular sum at the second lowest temperature, 0.36).

`.gitignore` leaves out every folder named `output`: add a new level file with `git add -f`.
