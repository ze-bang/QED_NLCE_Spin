# Measurements behind docs/audit_2026-11.md

Run with the `qed` engine importable (the `qed` Python package and its `_core` on `PYTHONPATH`).

| Script | What it measures |
| --- | --- |
| `isospectral_chains.py` | spectra of two graph-isomorphic 4-tetrahedron chains with different sublattice colourings, with and without Jpmpm (item 2) |
| `error_sizes.py` | C(T) errors of the pre-audit code: legacy topology set with induced bonds (order 5), topology vs coloured deduplication with Jpmpm (order 4), old vs corrected Euler |
| `error_sizes_colored.py` | the bond-set error in a coloured (in-field) set at order 5, and which legacy topology representatives through order 7 carry extra bonds |
| `oftlm_vs_exact.py ORDER` | OFTLM noise in the NLCE weights: clusters of >= 10 sites forced onto OFTLM vs the exact run (outputs under `$NLCE_AUDIT_DIR`, default `./audit_runs`) |
