#!/usr/bin/env python3
"""Test runner for the Andes Python->GPU JIT. Runs every demo as a subprocess and
gates on correctness markers + exit code. Compiled .so's are cached in TMPDIR, so
demos sharing a kernel/runtime don't recompile. Usage: python3 run_tests.py [--core]."""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Generic-API correctness demos (fast) + algorithm demos.
CORE = [
    "demo_map_reduce.py", "demo_extended.py", "min_demo.py",     # array map/filter/reduce
    "demo_dualrun.py",                                            # intrinsics, dual-run CPU==GPU
    "demo_float_math.py",                                        # float math, casts, Sum/Max/Min
    "demo_dtypes.py",                                            # float64/uint32/uint64 + close()
    "demo_reduce_sanity.py", "demo_flow.py",                      # flow builder
    "demo_subflow_while.py",                                     # subflow + while_loop
    "demo_device_subflow.py",                                    # device_subflow (on-device nested)
    "demo_wave.py",                                              # wave (self-relaunching)
    "demo_aggregate.py",                                         # aggregate -> host list
    "demo_aggregate_by_key.py",                                  # aggregate_by_key -> dict
    "demo_tricount.py", "demo_sssp_dot.py", "demo_persistent.py",  # for_each(_reduce)(_p)
    "recurse_demo.py",                                           # fixed recurse
    "demo_nqueens.py", "demo_nqueens_bundled.py",                # dynamic recurse (single + bundled)
    "demo_datadep_probe.py", "demo_probe_bundled.py", "demo_tid_probe.py",  # for_each/frontier probes
]
PERF = [
    "demo_nqueens_flow.py", "demo_nqueens_fast.py",
    "demo_nqueens_deep.py", "demo_nqueens_frontier.py",
]

FAIL = ("[FAIL]", "MISMATCH", "[WRONG]", "FAILURES PRESENT", "Traceback (most recent",
        "Aborted", "not ready and not skipped", "nvcc failed", "RuntimeError", "Error:")


def run(demos):
    results = []
    for name in demos:
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            print(f"[SKIP] {name} (missing)", flush=True); continue
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=900)
            out = p.stdout + "\n" + p.stderr
            bad = p.returncode != 0 or any(m in out for m in FAIL)
        except subprocess.TimeoutExpired:
            out, bad = "TIMEOUT (900s)", True
        dt = time.time() - t0
        results.append((name, not bad))
        print(f"[{'PASS' if not bad else 'FAIL'}] {name}  ({dt:.1f}s)", flush=True)
        if bad:
            print("    " + "\n    ".join(out.strip().splitlines()[-30:]), flush=True)
    npass = sum(1 for _, ok in results if ok)
    print(f"\n===== {npass}/{len(results)} passed =====", flush=True)
    return npass == len(results)


if __name__ == "__main__":
    if "--core" in sys.argv:
        demos = CORE
    elif "--perf" in sys.argv:
        demos = PERF
    else:
        demos = CORE + PERF
    sys.exit(0 if run(demos) else 1)
