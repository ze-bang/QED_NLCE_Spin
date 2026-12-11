# Reference output of QED_NLCE_Spin 7c059a3 (text tables, before the one-file output)

The summation tables an order-4 run of commit 7c059a3 wrote in its `nlc_results_order_4/` folder (the PNG,
logs and intermediates are left out). Made on a cluster node with the QED_Spin 0.7.1 build main-1b4db6b9.
`tests/test_compact_output.py` checks that the current code's `nlce.h5` holds the same numbers (pyrochlore to
1e-12; triangular to 1e-12 plus the rounding of its one-pass kernel, which differs between LAPACK builds at low
temperature; see the note above `_assert_tri_close`), and that `python -m qed_nlce.convert` reads these trees.

- `pyro/`: `qed-nlce --geometry pyrochlore --pipeline full_ed --max_order 4 --Jxx 0.25 --Jyy 0.25 --Jzz 1
  --h 0.4 --observables magnetization --thermo --temp_min 0.05 --temp_max 50 --temp_bins 30 --device cpu`
- `tri/`: `qed-nlce --geometry triangular_triangle --pipeline full_ed --max_order 4 --J1 1 --J2 0
  --Jz_ratio 0.5 --thermo --temp_min 0.05 --temp_max 50 --temp_bins 30 --device cpu`
