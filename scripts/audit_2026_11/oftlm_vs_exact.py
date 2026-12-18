"""OFTLM tier vs exact: noise in the NLCE weights of a [111]-field non-Kramers model.

Clusters with N >= N_MIN sites are forced onto OFTLM (oftlm_fallback, tiny cutoff and block cap);
the partial sums are compared with the all-exact run, order by order."""
import argparse, os, numpy as np
from qed_nlce.cli import main

J = ["--Jxx=-0.4", "--Jyy=-1.0", "--Jzz=1.3", "--h=0.8"]
grid = ["--temp_min=0.1", "--temp_max=50", "--temp_bins=40"]


def run(tag, extra):
    import qed_nlce
    base = os.path.join(root, tag)
    if not os.path.isfile(os.path.join(base, "nlce.h5")):
        assert main(["--geometry=pyrochlore", "--pipeline=full_ed", f"--max_order={order}",
                     f"--base_dir={base}", "--no_cache", "--parallel",
                     f"--num_cores={os.environ.get('SLURM_CPUS_PER_TASK', '4')}"]
                    + J + grid + extra) == 0
    p = qed_nlce.load(base)[0]
    C = p["specific_heat"]
    return p["T"], C["partial"].T, C.get("stderr")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("order", nargs="?", type=int, default=4, help="largest NLCE order (default 4)")
    order = ap.parse_args().order
    root = os.path.join(os.environ.get("NLCE_AUDIT_DIR", "audit_runs"), "oftlm_o%d" % order)
    os.makedirs(root, exist_ok=True)
    T, Cex, _ = run("exact", [])
    force = ["--oftlm_fallback", "--oftlm_cutoff=512", "--exact_max_block=1"]   # N >= 10 -> OFTLM
    for R in (20, 200):
        _, Cft, err = run(f"oftlm_R{R}", force + [f"--oftlm_num_samples={R}", "--oftlm_num_seeds=4"])
        print(f"R = {R} random vectors per cluster (4 seeds)")
        for i in range(0, len(T), 4):
            inc = Cex[i, -1] - Cex[i, -2]
            print(f"  T={T[i]:8.3f}  C_exact(o{order})={Cex[i, -1]:.6f}  dev={Cft[i, -1] - Cex[i, -1]:+.2e}"
                  f"  |last increment|={abs(inc):.2e}  quoted sigma={err[i] if err is not None else float('nan'):.2e}")
        rel = np.max(np.abs(Cft[:, -1] - Cex[:, -1]) / np.maximum(np.abs(Cex[:, -1] - Cex[:, -2]), 1e-12))
        print(f"  max |OFTLM - exact| / |last-order increment| = {rel:.3g}")
