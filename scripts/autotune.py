#!/usr/bin/env python3
"""
Andes Autotuner

Usage:
    python3 scripts/autotune.py \
        --source-dir /path/to/andes \
        --target my_benchmark \
        --run ./examples/my_benchmark \
        [--strategy linear|grid] \
        [--nthreads 8] [--runs 3] \
        [--cmake-args "..."] [--tmp-dir /tmp/andes_autotune]
"""

import argparse, itertools, json, os, re, shutil, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_cmd(cmd, capture=True, allow_fail=False, quiet=False):
    if not quiet:
        print(f"  $ {cmd}", file=sys.stderr)
    r = subprocess.run(cmd, shell=True, capture_output=capture, text=True)
    if r.returncode != 0 and not allow_fail:
        print(f"FAILED: {cmd}", file=sys.stderr)
        if r.stderr: print(r.stderr[:500], file=sys.stderr)
        sys.exit(1)
    return (r.stdout or "") + (r.stderr or "") if capture else ""


def progress_bar(done, total, width=40):
    pct = done / total if total else 1
    filled = int(width * pct)
    print(f"\r  [{'█'*filled}{'░'*(width-filled)}] {done}/{total} ({pct*100:.0f}%)", end="", file=sys.stderr)
    if done == total: print(file=sys.stderr)


def powers_of_2_in_range(lo, hi):
    vals, v = [], 1
    while v <= hi:
        if v >= lo: vals.append(v)
        v *= 2
    return vals


def extract_time_ms(output):
    for line in output.splitlines():
        m = re.search(r'ANDES_AUTOTUNE_TIME_MS\s+([\d.]+)', line)
        if m: return float(m.group(1))
    return None


def run_candidate(exe, n_runs):
    times = []
    for _ in range(n_runs):
        t = extract_time_ms(run_cmd(exe, allow_fail=True, quiet=True))
        if t is not None: times.append(t)
    return sorted(times)[len(times)//2] if times else None


def make_defs(config, stop_after=None):
    d = " ".join(f"-DANDES_TUNE_STEP_{i}_BLOCK={b}" for i, b in config.items())
    if stop_after is not None: d += f" -DANDES_TUNE_STOP_AFTER_STEP={stop_after}"
    return d



def resolve_exe(run_tpl, build_dir):
    exe = run_tpl.replace("{build}", build_dir)
    if "{build}" not in run_tpl:
        exe = os.path.join(build_dir, run_tpl)
    return exe


# ── Discovery ────────────────────────────────────────────────────────────────

def discover(source_dir, tmp_dir, target, run_tpl, cmake_args):
    print("\n=== Phase 1: Discovering tunable steps ===", file=sys.stderr)
    bdir = os.path.join(tmp_dir, "discovery")
    cpm = os.path.join(os.path.abspath(tmp_dir), "cpm_cache")
    run_cmd(f"cmake -S {source_dir} -B {bdir} -DCPM_SOURCE_CACHE={cpm} -DANDES_AUTOTUNE=ON -DANDES_STATS=OFF {cmake_args}")
    run_cmd(f"cmake --build {bdir} --target {target} -j")

    output = run_cmd(resolve_exe(run_tpl, bdir), allow_fail=True)
    steps, in_block = [], False
    for line in output.splitlines():
        if "ANDES_AUTOTUNE_BEGIN" in line: in_block = True; continue
        if "ANDES_AUTOTUNE_END" in line: in_block = False; continue
        if in_block:
            try: steps = json.loads(line).get("steps", [])
            except: pass

    tunable = [s for s in steps if s.get("tunable")]
    print(f"Found {len(steps)} steps, {len(tunable)} tunable:", file=sys.stderr)
    for s in steps:
        m = " [TUNABLE]" if s.get("tunable") else ""
        print(f"  Step {s['index']}: {s['op']} block={s['block']}{m}", file=sys.stderr)
        if s.get("tunable"): print(f"    range: [{s['min_block']}, {s['max_block']}]", file=sys.stderr)
    return steps, tunable


# ── Linear ───────────────────────────────────────────────────────────────────

def tune_linear(source_dir, tmp_dir, target, run_tpl, tunable, all_steps, cmake_args, n_runs, nthreads):
    print("\n=== Phase 2: Linear tuning ===", file=sys.stderr)
    best_config = {s["index"]: s["block"] for s in tunable}
    step_indices = [s["index"] for s in all_steps]

    for step in tunable:
        idx = step["index"]
        candidates = powers_of_2_in_range(step["min_block"], step["max_block"])
        print(f"\nTuning step {idx} ({step['op']}): {len(candidates)} candidates", file=sys.stderr)

        # Configure all serially, build in parallel
        jobs = []
        for bs in candidates:
            config = dict(best_config); config[idx] = bs
            defs = make_defs(config, stop_after=idx) + " -DANDES_AUTOTUNE=ON -DANDES_STATS=OFF"
            cdir = os.path.join(tmp_dir, f"step_{idx}", f"block_{bs}")
            cpm = os.path.join(os.path.abspath(tmp_dir), "cpm_cache")
            run_cmd(f"cmake -S {source_dir} -B {cdir} -DCPM_SOURCE_CACHE={cpm} {defs} {cmake_args}", quiet=True)
            jobs.append((cdir, bs))

        print(f"  Building {len(jobs)} candidates...", file=sys.stderr)
        built = {}
        with ThreadPoolExecutor(max_workers=nthreads) as pool:
            futs = {pool.submit(run_cmd, f"cmake --build {cdir} --target {target} -j", True, True, True): bs
                    for cdir, bs in jobs}
            done = 0
            for f in as_completed(futs):
                done += 1; progress_bar(done, len(jobs))
                built[futs[f]] = jobs[[b for _, b in jobs].index(futs[f])][0]

        best_time, best_block = float('inf'), step["block"]
        for bs in candidates:
            if bs not in built: continue
            t = run_candidate(resolve_exe(run_tpl, built[bs]), n_runs)
            if t is not None:
                print(f"    block={bs:>4d}: {t:.4f} ms", file=sys.stderr)
                if t < best_time: best_time, best_block = t, bs
            else:
                print(f"    block={bs:>4d}: (failed)", file=sys.stderr)

        best_config[idx] = best_block
        print(f"  → Best: block={best_block} ({best_time:.4f} ms)", file=sys.stderr)
        shutil.rmtree(os.path.join(tmp_dir, f"step_{idx}"), ignore_errors=True)
    return best_config


# ── Grid (single build dir) ─────────────────────────────────────────────────

def tune_grid(source_dir, tmp_dir, target, run_tpl, tunable, all_steps, cmake_args, n_runs, nthreads):
    print("\n=== Phase 2: Grid search ===", file=sys.stderr)

    per_step = [[(s["index"], bs) for bs in powers_of_2_in_range(s["min_block"], s["max_block"])]
                for s in tunable]
    all_combos = list(itertools.product(*per_step))
    print(f"  {len(all_combos)} combinations, {nthreads} build threads + 1 GPU runner", file=sys.stderr)

    # Find source file
    src_files = glob.glob(os.path.join(source_dir, "**", f"{target}.cu"), recursive=True)
    if not src_files:
        print(f"  ERROR: Cannot find {target}.cu in {source_dir}", file=sys.stderr)
        return {}
    src_file = os.path.abspath(src_files[0])

    # Generate CMakeLists.txt with one target per combo
    grid_dir = os.path.join(tmp_dir, "grid")
    build_dir = os.path.join(grid_dir, "build")
    os.makedirs(grid_dir, exist_ok=True)

    cmake_lines = [
        'cmake_minimum_required(VERSION 3.18 FATAL_ERROR)',
        'project(andes_autotune LANGUAGES CXX CUDA)',
        f'set(CMAKE_CUDA_FLAGS "${{CMAKE_CUDA_FLAGS}} -rdc=true -lcudadevrt -lcudart --extended-lambda")',
        f'set(CMAKE_CXX_STANDARD 20)',
        f'include({os.path.abspath(source_dir)}/cmake/EvalGpuArchs.cmake)',
        f'evaluate_gpu_archs(GPU_ARCHS)',
        f'add_subdirectory({os.path.abspath(source_dir)} andes_src EXCLUDE_FROM_ALL)',
        '',
    ]

    combo_info = []
    for ci, combo in enumerate(all_combos):
        config = {idx: bs for idx, bs in combo}
        label = "_".join(f"{idx}_{bs}" for idx, bs in combo)
        tgt = f"tune_{label}"
        combo_info.append((ci, tgt, config, combo))

        defs_list = [f"ANDES_TUNE_STEP_{i}_BLOCK={b}" for i, b in config.items()]
        defs_list.append("ANDES_AUTOTUNE")
        defs_str = " ".join(defs_list)
        cmake_lines += [
            f'add_executable({tgt} {src_file})',
            f'target_link_libraries({tgt} PRIVATE andes cudadevrt cudart)',
            f'target_compile_definitions({tgt} PRIVATE {defs_str})',
            f'set_target_properties({tgt} PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_ARCHITECTURES "${{GPU_ARCHS}}")',
            '',
        ]

    with open(os.path.join(grid_dir, "CMakeLists.txt"), "w") as f:
        f.write("\n".join(cmake_lines))

    # Single configure
    print(f"  Configuring {len(all_combos)} targets...", file=sys.stderr)
    cpm = os.path.join(os.path.abspath(tmp_dir), "cpm_cache")
    run_cmd(f"cmake -S {grid_dir} -B {build_dir} -DCPM_SOURCE_CACHE={cpm} {cmake_args}")

    # Producer-consumer: build threads -> run queue -> GPU runner
    import threading, queue as qmod
    run_queue = qmod.Queue()
    results_lock = threading.Lock()
    results = {}
    done_compile = [0]
    done_run = [0]
    best = [float('inf'), {}]

    def build_worker(ci, tgt, config, combo):
        """Build one target, push to run queue."""
        run_cmd(f"cmake --build {build_dir} --target {tgt} -j", quiet=True, allow_fail=True)
        
        exe = os.path.join(build_dir, tgt)
        
        with results_lock:
            done_compile[0] += 1
            print(f"\r  Built {done_compile[0]}/{len(all_combos)}, ran {done_run[0]}/{len(all_combos)}    ",
                  end="", file=sys.stderr)

        run_queue.put((ci, tgt, config, combo, exe))

    def gpu_runner():
        """Pop built exes and run them serially."""
        while True:
            item = run_queue.get()
            if item is None:
                break
            ci, tgt, config, combo, exe = item
            label = " ".join(f"s{idx}={bs}" for idx, bs in combo)

            t = run_candidate(exe, n_runs) if os.path.isfile(exe) else None

            with results_lock:
                results[ci] = (t, config)
                done_run[0] += 1
                new_best = ""
                if t is not None and t < best[0]:
                    best[0], best[1] = t, config
                    new_best = " ★"
                t_str = f"{t:.4f} ms" if t is not None else "(failed)"
                best_str = f"{best[0]:.4f}" if best[0] < float('inf') else "?"
                print(f"\r  Built {done_compile[0]}/{len(all_combos)}, ran {done_run[0]}/{len(all_combos)} | "
                      f"{label}: {t_str}{new_best}  best={best_str} ms    ", file=sys.stderr)

            run_queue.task_done()

    # Start GPU runner
    runner = threading.Thread(target=gpu_runner, daemon=True)
    runner.start()

    # Build targets — serialized through build_lock but overlapping with GPU runs
    with ThreadPoolExecutor(max_workers=nthreads) as pool:
        futs = [pool.submit(build_worker, ci, tgt, cfg, combo)
                for ci, tgt, cfg, combo in combo_info]
        for f in as_completed(futs):
            try: f.result()
            except Exception as e:
                print(f"\n  build error: {e}", file=sys.stderr)

    # Signal runner to stop
    run_queue.put(None)
    runner.join()

    shutil.rmtree(grid_dir, ignore_errors=True)
    print(f"\n\n  → Best: {best[0]:.4f} ms", file=sys.stderr)
    return best[1]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Andes block size autotuner")
    p.add_argument("--source-dir", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--run", required=True, help="Exe path relative to build dir, or use {build} placeholder")
    p.add_argument("--strategy", default="linear", choices=["linear", "grid"])
    p.add_argument("--nthreads", type=int, default=8)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cmake-args", default="")
    p.add_argument("--tmp-dir", default="/tmp/andes_autotune")
    args = p.parse_args()

    args.source_dir = os.path.abspath(args.source_dir)
    os.makedirs(args.tmp_dir, exist_ok=True)
    for item in os.listdir(args.tmp_dir):
        shutil.rmtree(os.path.join(args.tmp_dir, item), ignore_errors=True)

    steps, tunable = discover(args.source_dir, args.tmp_dir, args.target, args.run, args.cmake_args)
    if not tunable:
        print("No tunable steps found.", file=sys.stderr); sys.exit(0)

    if args.strategy == "grid":
        best = tune_grid(args.source_dir, args.tmp_dir, args.target, args.run,
                         tunable, steps, args.cmake_args, args.runs, args.nthreads)
    else:
        best = tune_linear(args.source_dir, args.tmp_dir, args.target, args.run,
                           tunable, steps, args.cmake_args, args.runs, args.nthreads)

    print("\n=== Results ===", file=sys.stderr)
    for idx, block in sorted(best.items()):
        s = next((s for s in tunable if s["index"] == idx), None)
        print(f"  Step {idx} ({s['op'] if s else '?'}): block={block}", file=sys.stderr)
    print(" ".join(f"-DANDES_TUNE_STEP_{i}_BLOCK={b}" for i, b in sorted(best.items())))


if __name__ == "__main__":
    main()
