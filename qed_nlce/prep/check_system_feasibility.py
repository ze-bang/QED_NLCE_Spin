#!/usr/bin/env python3
"""
Rough memory sizing for exact diagonalization of N spin-1/2 sites, run by hand (qed-nlce does not call it).

Estimate: D x 16 bytes (one complex double per amplitude) x the number of length-D vectors the method holds at
once (``--method``); FULL holds the dense matrix instead, D x D x 16 bytes. D, the Hilbert-space dimension, is
2^N, or C(N, n_up) with ``--fixed-sz``, divided by ``--symmetry-factor`` with ``--symmetries``. It fits on the
CPU if it is below 0.8 times the available RAM (MemAvailable in /proc/meminfo), and on a GPU if it is below 1.25
times that GPU's memory (nvidia-smi). Exit status: 0 if it fits on the CPU or on a GPU, 1 if not, 2 for a usage
error.

How qed-nlce itself decides (qed_nlce.core.dense_ed.run_ed_in_process): every cluster is solved exactly with
``qed.spectrum``, block by block after reduction by the cluster's spatial symmetries, U(1)-Sz, spin flip and time
reversal. A cluster with 2^N above ``--oftlm_cutoff`` (default 2^18) is first checked against
``--exact_max_block`` (largest symmetry block, default 120000) and ``--exact_max_sector`` (largest Sz sector,
default 800000); if it exceeds them it is still solved exactly, with a warning, unless ``--oftlm_fallback`` is
given, which sends it to the stochastic OFTLM tier. So FULL here, without symmetry, is a worst-case upper bound:
the real peak is set by the largest block, often orders of magnitude smaller. Don't use this script to declare an
order-7/8 cluster infeasible; size a real cluster with a real run. OFTLM sizes the opt-in OFTLM tier (16 exactly
resolved states + about 12 Lanczos vectors). The other methods are generic working-set models of ED codes;
qed-nlce runs none of them.
"""

import argparse
import sys
import subprocess
import os
from typing import Dict

# Every --method value estimate_memory_requirements() has a memory model for; any other is refused.
METHODS = ("LANCZOS", "LANCZOS_SELECTIVE", "LANCZOS_NO_ORTHO", "FTLM", "LTLM", "FTLM_GPU_FIXED_SZ",
           "LANCZOS_GPU_FIXED_SZ", "mTPQ", "cTPQ", "mTPQ_GPU", "DAVIDSON", "FULL", "OFTLM")

def binomial(n: int, k: int) -> int:
    """Compute binomial coefficient C(n,k)"""
    if k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)  # Take advantage of symmetry
    c = 1
    for i in range(k):
        c = c * (n - i) // (i + 1)
    return c

def get_system_memory() -> int:
    """Available system RAM in bytes: MemAvailable of /proc/meminfo, else psutil."""
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024   # the file gives kB
    try:
        import psutil
    except ImportError:
        raise RuntimeError("cannot tell the available RAM: /proc/meminfo has no MemAvailable line and "
                           "psutil is not installed (pip install psutil)") from None
    return psutil.virtual_memory().available

def get_gpu_memory() -> Dict[int, int]:
    """Memory of each GPU in bytes (device id -> bytes); empty when there is no nvidia-smi or no usable GPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}
    # nvidia-smi gives MiB
    return {i: int(mib) * 1024 * 1024 for i, mib in enumerate(result.stdout.split())}

def format_bytes(bytes_val: int) -> str:
    """Format bytes in human-readable form"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} PB"

def estimate_memory_requirements(
    num_sites: int,
    use_fixed_sz: bool = False,
    n_up: int = None,
    use_symmetries: bool = False,
    symmetry_reduction: float = 10.0,  # Typical reduction factor
    method: str = "LANCZOS",
    krylov_dim: int = 200
) -> Dict[str, any]:
    """
    Estimate memory requirements for ED calculation
    
    Returns:
        Dict with keys: hilbert_dim, vector_size, total_memory, feasible, recommendation
    """
    
    # Complex number: 16 bytes (8 bytes real + 8 bytes imag)
    COMPLEX_SIZE = 16
    
    # Calculate Hilbert space dimension
    if use_fixed_sz:
        if n_up is None:
            n_up = num_sites // 2
        hilbert_dim = binomial(num_sites, n_up)
    else:
        hilbert_dim = 2 ** num_sites
    
    # Apply symmetry reduction
    if use_symmetries:
        hilbert_dim = hilbert_dim // symmetry_reduction
    
    # Memory per vector
    vector_size = hilbert_dim * COMPLEX_SIZE
    
    # Estimate total memory based on method
    if method in ["LANCZOS", "LANCZOS_SELECTIVE", "LANCZOS_NO_ORTHO"]:
        # Lanczos: needs ~3-5 vectors at a time
        total_memory = vector_size * 5
    elif method in ["FTLM", "LTLM"]:
        # FTLM: Optimized memory usage with block reorthogonalization
        # Typically only needs 5-10 active Krylov vectors + working space
        # The full Krylov basis is only needed for diagonalization (done on small matrix)
        total_memory = vector_size * 10  # 10 active vectors is realistic
    elif method in ["FTLM_GPU_FIXED_SZ", "LANCZOS_GPU_FIXED_SZ"]:
        # GPU methods: More memory efficient due to on-device operations
        # Typically only 3-5 vectors on GPU at once
        total_memory = vector_size * 5
    elif method in ["mTPQ", "cTPQ", "mTPQ_GPU"]:
        # TPQ: Multiple samples but sequential, only 2-3 vectors active
        total_memory = vector_size * 3
    elif method == "DAVIDSON":
        # Davidson: larger subspace
        total_memory = vector_size * min(50, krylov_dim)
    elif method == "FULL":
        # Full diagonalization: needs to store matrix. NOTE: worst-case
        # UPPER BOUND -- the pipeline's exact tier (qed.spectrum)
        # block-diagonalizes by every available symmetry first, so the
        # true peak is max_block_dim^2, often orders of magnitude less.
        total_memory = hilbert_dim * hilbert_dim * COMPLEX_SIZE
    elif method == "OFTLM":
        # Matrix-free OFTLM (the pipeline's large-cluster tier):
        # num_exact exactly-resolved low-lying vectors + a handful of
        # active Lanczos vectors; the Krylov basis is never fully
        # materialized in the full Hilbert space.
        num_exact = 16  # pipeline default (--oftlm_num_exact)
        total_memory = vector_size * (num_exact + 12)
    else:
        raise ValueError(f"unknown method {method!r}: choose one of {', '.join(METHODS)}")
    
    # Check feasibility
    system_memory = get_system_memory()
    gpu_memories = get_gpu_memory()
    
    feasible_cpu = system_memory > 0 and total_memory < system_memory * 0.8  # Use 80% threshold
    feasible_gpu = any(mem > total_memory * 0.8 for mem in gpu_memories.values())
    
    # Generate recommendation
    recommendation = []
    
    if hilbert_dim > 1e9:
        recommendation.append("⚠️  VERY LARGE SYSTEM - Use dimension reduction!")
        if not use_fixed_sz:
            recommendation.append("   → Enable Fixed-Sz (--fixed-sz --n-up=N)")
        if not use_symmetries:
            recommendation.append("   → Consider spatial symmetries (--symmetries --symmetry-factor=X)")
    
    if vector_size > 20e9:  # > 20 GB per vector
        recommendation.append("⚠️  Large memory per vector")
        if method not in ["FTLM", "LTLM", "mTPQ", "cTPQ"]:
            recommendation.append("   → Use FTLM/LTLM/TPQ methods (avoid full storage)")
    
    if not feasible_cpu and not feasible_gpu:
        recommendation.append("❌ INSUFFICIENT MEMORY")
        recommendation.append(f"   Required: {format_bytes(total_memory)}")
        recommendation.append(f"   Available CPU: {format_bytes(system_memory)}")
        if gpu_memories:
            max_gpu = max(gpu_memories.values())
            recommendation.append(f"   Available GPU: {format_bytes(max_gpu)}")
        
        # Suggest alternatives
        if not use_fixed_sz:
            reduction_with_fixed_sz = 2 ** num_sites / binomial(num_sites, num_sites // 2)
            recommendation.append(f"\n   Try Fixed-Sz: ~{reduction_with_fixed_sz:.1f}× smaller")
        if not use_symmetries:
            recommendation.append("   Try symmetries: ~10-100× smaller (system dependent)")
        recommendation.append("   Use FTLM method: Only stores Krylov vectors")
    
    elif feasible_gpu and not feasible_cpu:
        recommendation.append("✅ FEASIBLE WITH GPU")
        best_gpu = max(gpu_memories.items(), key=lambda x: x[1])
        recommendation.append(f"   Use GPU {best_gpu[0]} with {format_bytes(best_gpu[1])} memory")
        recommendation.append(f"   Add --method=FTLM_GPU_FIXED_SZ or LANCZOS_GPU_FIXED_SZ")
    
    elif feasible_cpu:
        recommendation.append("✅ FEASIBLE WITH CPU")
        recommendation.append(f"   Estimated memory: {format_bytes(total_memory)}")
        if feasible_gpu:
            recommendation.append("   GPU also available - consider GPU methods for speed")
    
    return {
        "num_sites": num_sites,
        "use_fixed_sz": use_fixed_sz,
        "n_up": n_up,
        "use_symmetries": use_symmetries,
        "hilbert_dim": hilbert_dim,
        "vector_size": vector_size,
        "total_memory": total_memory,
        "system_memory": system_memory,
        "gpu_memories": gpu_memories,
        "feasible_cpu": feasible_cpu,
        "feasible_gpu": feasible_gpu,
        "recommendation": recommendation
    }

def print_analysis(results: Dict):
    """Print formatted analysis"""
    print("\n" + "="*70)
    print("ED SYSTEM FEASIBILITY ANALYSIS")
    print("="*70)
    
    print(f"\nSystem Configuration:")
    print(f"  Sites:              {results['num_sites']}")
    print(f"  Fixed-Sz:           {results['use_fixed_sz']}")
    if results['use_fixed_sz']:
        print(f"  n_up:               {results['n_up']}")
    print(f"  Spatial symmetries: {results['use_symmetries']}")
    
    print(f"\nHilbert Space:")
    print(f"  Dimension:          {results['hilbert_dim']:,}")
    print(f"  Vector size:        {format_bytes(results['vector_size'])}")
    print(f"  Est. total memory:  {format_bytes(results['total_memory'])}")
    
    print(f"\nAvailable Resources:")
    print(f"  System RAM:         {format_bytes(results['system_memory'])}")
    if results['gpu_memories']:
        for gpu_id, mem in results['gpu_memories'].items():
            print(f"  GPU {gpu_id} memory:      {format_bytes(mem)}")
    else:
        print(f"  GPU memory:         Not available")
    
    print(f"\nFeasibility:")
    print(f"  CPU:                {'✅ Yes' if results['feasible_cpu'] else '❌ No'}")
    print(f"  GPU:                {'✅ Yes' if results['feasible_gpu'] else '❌ No'}")
    
    if results['recommendation']:
        print(f"\nRecommendations:")
        for rec in results['recommendation']:
            print(f"  {rec}")
    
    print("\n" + "="*70 + "\n")

def parse_args(argv=None) -> argparse.Namespace:
    """Read the options; wrong input (an unknown option or method, a value out of range, an option that the
    other options make ineffective) is a usage error, exit status 2."""
    ap = argparse.ArgumentParser(
        prog="check_system_feasibility.py",
        description=__doc__.strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit status: 0 if the estimate fits on the CPU or on a GPU, 1 if not, 2 for a usage error.\n\n"
               "Examples:\n"
               "  check_system_feasibility.py 32 --fixed-sz                  # 32 sites in the Sz = 0 sector\n"
               "  check_system_feasibility.py 32 --fixed-sz --symmetries     # ... and a 10-fold symmetry reduction\n"
               "  check_system_feasibility.py 32 --fixed-sz --method=FTLM    # ... with FTLM's working set")
    ap.add_argument("num_sites", type=int, help="number of spin-1/2 sites N")
    ap.add_argument("--fixed-sz", action="store_true",
                    help="count one Sz sector, C(N, n_up) states, instead of all 2^N")
    ap.add_argument("--n-up", type=int, default=None, metavar="N_UP",
                    help="number of up spins in that sector (needs --fixed-sz; default N // 2)")
    ap.add_argument("--symmetries", action="store_true",
                    help="divide the dimension by --symmetry-factor")
    ap.add_argument("--symmetry-factor", type=float, default=None, metavar="X",
                    help="expected reduction by spatial symmetry, at least 1 (needs --symmetries; default 10)")
    ap.add_argument("--method", choices=METHODS, default="LANCZOS",
                    help="whose working set to count (default LANCZOS); FULL and OFTLM are qed-nlce's two tiers, see above")
    ap.add_argument("--krylov-dim", type=int, default=None, metavar="K",
                    help="Krylov dimension, at least 1 (only --method DAVIDSON uses it; default 200)")
    args = ap.parse_args(argv)
    if args.num_sites < 1:
        ap.error(f"num_sites must be at least 1, not {args.num_sites}")
    if args.n_up is not None:
        if not args.fixed_sz:
            ap.error("--n-up needs --fixed-sz (without it all 2^N states are counted)")
        if not 0 <= args.n_up <= args.num_sites:
            ap.error(f"--n-up must be between 0 and num_sites = {args.num_sites}, not {args.n_up}")
    if args.symmetry_factor is not None:
        if not args.symmetries:
            ap.error("--symmetry-factor needs --symmetries (without it no reduction is applied)")
        if not args.symmetry_factor >= 1:
            ap.error(f"--symmetry-factor must be at least 1, not {args.symmetry_factor}")
    else:
        args.symmetry_factor = 10.0
    if args.krylov_dim is not None:
        if args.method != "DAVIDSON":
            ap.error(f"--krylov-dim only enters --method DAVIDSON, not --method {args.method}")
        if args.krylov_dim < 1:
            ap.error(f"--krylov-dim must be at least 1, not {args.krylov_dim}")
    else:
        args.krylov_dim = 200
    return args

def main(argv=None):
    args = parse_args(argv)
    results = estimate_memory_requirements(
        num_sites=args.num_sites,
        use_fixed_sz=args.fixed_sz,
        n_up=args.n_up,
        use_symmetries=args.symmetries,
        symmetry_reduction=args.symmetry_factor,
        method=args.method,
        krylov_dim=args.krylov_dim
    )
    
    print_analysis(results)
    
    # Return exit code based on feasibility
    if results['feasible_cpu'] or results['feasible_gpu']:
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
