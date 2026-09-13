#!/usr/bin/env python3
"""Runner for the pyjit ports of andes_benchmarks' canonical benchmarks. Each
bench_<name>.py replicates the algorithm + workload of the matching
andes_artifact/andes_benchmarks/tests/src/<name>.cu and self-validates (against a
CPU reference or a known answer), printing an [OK]/[FAIL] line + GPU ms.

Runs each as a subprocess and gates on the correctness markers + exit code.
Usage: python3 run_benchmarks.py"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# The 8 canonical benchmarks that map to the restricted Python->CUDA transpiler.
BENCHMARKS = [
    "bench_fibonacci.py",        # recurse + cutoff coarsening
    "bench_prime_sieve.py",      # segmented Sieve of Eratosthenes
    "bench_n_queens.py",         # wavefront N-Queens via frontier()
    "bench_tricount.py",         # triangle counting (merge + adaptive)
    "bench_sssp.py",             # BFS/SSSP via frontier() + atomic_cas
    "bench_pagerank.py",         # PageRank via wave() (ping-pong iterations)
    "bench_smith_waterman.py",   # anti-diagonal DP via wave()
    "bench_miniweather.py",      # 2D compressible-fluid stencil (RK3)
]

# Not ported: their GPU algorithms need machinery the restricted transpiler can't
# express (shared-memory warp-cooperative tiles / device-side node allocation /
# multi-value wave-state phase machines). Documented in BENCHMARKS.md.
NOT_PORTED = {
    "spgemm":     "shared-memory 16x16 tiles + warp cooperation (__shfl, cg::reduce)",
    "karatsuba":  "device-side KaratsubaNode allocation + atomic child-combine",
    "mst":        "4-value wave state + union-find phase machine (FINDMIN/MERGE/COMPRESS)",
    "radix_tree": "7-phase ANSV pipeline with monotonic stacks + multi-level scans",
}

FAIL = ("[FAIL]", "MISMATCH", "Traceback (most recent", "Aborted", "nvcc failed",
        "RuntimeError", "Error:", "exit=1")


def run(demos):
    results = []
    for name in demos:
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            print(f"[SKIP] {name} (missing)", flush=True)
            continue
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, path], capture_output=True,
                               text=True, timeout=1800)
            out = p.stdout + "\n" + p.stderr
            bad = p.returncode != 0 or any(m in out for m in FAIL)
        except subprocess.TimeoutExpired:
            out, bad = "TIMEOUT (1800s)", True
        dt = time.time() - t0
        results.append((name, not bad))
        print(f"[{'PASS' if not bad else 'FAIL'}] {name}  ({dt:.1f}s)", flush=True)
        for line in out.strip().splitlines():
            if "[OK]" in line or "[FAIL]" in line:
                print("    " + line, flush=True)
        if bad:
            print("    " + "\n    ".join(out.strip().splitlines()[-15:]), flush=True)
    npass = sum(1 for _, ok in results if ok)
    print(f"\n===== {npass}/{len(results)} benchmarks passed =====", flush=True)
    print(f"(not ported: {', '.join(sorted(NOT_PORTED))} — see BENCHMARKS.md)", flush=True)
    return npass == len(results)


if __name__ == "__main__":
    sys.exit(0 if run(BENCHMARKS) else 1)
