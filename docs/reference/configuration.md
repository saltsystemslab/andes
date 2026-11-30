# Build & Environment Reference

Andes is configured in three ways:

- **CMake cache options**, set at configure time with `cmake -D<NAME>=<value>`. Options such as `ANDES_DEBUG` add a compile definition of the same name to every target that links `andes::andes`.
- **Compile definitions**, read by the headers with `#ifdef` / `#ifndef`. Those without a CMake option are passed through the compiler flags, e.g. `cmake .. -DCMAKE_CUDA_FLAGS="-DANDES_STATS_TASKTIME"`, or with `target_compile_definitions` in your own project. Passing a bare `-DNAME=ON` to `cmake` does **not** define a macro unless a CMake option of that name exists.
- **Environment variables**, read at run time.

## CMake options

| Option | Default | Meaning |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | `Debug` adds `-G -g` (device debug info). |
| `GPU_ARCHS` | autodetected | CUDA architectures to build for, e.g. `90` or `"80;90"`. Set it when the configure node has no GPU; without a visible GPU the probe warns and falls back to `90`. |
| `GTEST_GPU_ARCHS` | `GPU_ARCHS` | Architectures for the correctness-test binaries only. |
| `ANDES_DEBUG` | `OFF` | Defines `ANDES_DEBUG`: compiles in `andes_assert` checks and other debug-only validation. |
| `ANDES_STATS` | `OFF` | Defines `ANDES_STATS`: per-round statistics and the flow profiler; reports print after every `launch_tasks()`. See [Performance Stats](../concepts/stats.md). |
| `LINFO` | `OFF` | Adds `-lineinfo` for Nsight Compute. |
| `PTXAS_VERBOSE` | `OFF` | Adds `-Xptxas=-v` (register and shared-memory usage per kernel). |
| `ANDES_POISON` | `OFF` | Defines `ANDES_POISON`: red zones around every allocation; traps on out-of-bounds writes and use-after-free. Debug only. See [Memory Safety](../concepts/memory-safety.md). |
| `ANDES_TRACK_ALLOCS` | `OFF` | Defines `ANDES_TRACK_ALLOCS`: allocation tracker that reports leaks by call site. Debug only. |
| `ANDES_TRACK_MIN_ALLOC` | `32` | Tracker sizing: slots = pool bytes / this value x `ANDES_TRACK_LOAD_FACTOR`. Always passed as a compile definition. |
| `ANDES_TRACK_LOAD_FACTOR` | `2` | Tracker sizing multiplier (see above). |
| `ANDES_USE_BUDDY_ALLOCATOR` | `OFF` | Use a simple buddy allocator instead of Gallatin (for allocator comparisons). |
| `ANDES_AUTOTUNE` | `ON` | Defines `ANDES_AUTOTUNE` and the include/arch information the in-process JIT driver behind `.submit_autotune()` needs. When `OFF`, `.submit_autotune()` is a plain submit. |
| `ANDES_CORRECTNESS` | `ON` at top level | Build the correctness tests. |
| `ANDES_BENCHMARKS` | `OFF` | Build the standalone benchmarks (requires `ANDES_CORRECTNESS`). |
| `ANDES_DEBUG_TESTS` | `ON` at top level | Build the programs in `debug/`. |
| `ANDES_DEMOS` | `ON` at top level | Build the programs in `demos/`. |
| `ANDES_EXAMPLES` | `ON` at top level | Build the programs in `examples/`. |
| `BUILD_DOCS` | `OFF` | Add a `docs` target that runs Doxygen. |
| `ANDES_INSTALL` | `ON` at top level | Generate install rules and a `find_package(andes)` config. |

"At top level" means the option defaults to `ON` when Andes is the top-level project and `OFF` when it is consumed through `add_subdirectory` / `FetchContent`.

The `CMakePresets.json` presets combine these: `default`, `dev-debug`, `dev-sanitizer`, `release-profile`, `stats`, `autotune`.

## Compile definitions

| Macro | Default | Meaning |
|---|---|---|
| `ANDES_DISABLE_AUTOTUNE` | undefined | Compile the JIT autotune driver out (faster compiles); `.submit_autotune()` becomes a plain submit. Overrides `ANDES_AUTOTUNE`. |
| `ANDES_DEBUG_PRINT_FUSION` | undefined | With `ANDES_DEBUG`, print the fusion grouping of each flow. |
| `ANDES_STATS_TASKTIME` | undefined | With `ANDES_STATS`, per-round task, allocator and enqueue duration histograms. Diagnostic. |
| `ANDES_STATS_EXACT_END` | undefined | With `ANDES_STATS`, record every thread's exit time. Implied by `ANDES_STATS_TASKTIME`. |
| `ANDES_STATS_SEGMENTS` | `0` | With `ANDES_STATS`, record Gallatin segments per round (costly). |
| `ANDES_STATS_MAX_ROUNDS` | `4096` | Rounds kept in the per-round stats arrays. |
| `ANDES_RECURSE_HEARTBEAT_NS` | `0` | Heartbeat promotion for folded recursion (`.recurse().saturate()` into a reduce or a close): a task that has folded subtrees inline for this many ns spawns its remaining children as real tasks, so a long folded subtree can be split back out. 0 = off (the fold runs to completion inline). Opt-in: on n_queens_naive (d4067) 200 us was 5% slower than off. `andes::heartbeat_splits()` counts tasks that split. |
| `ANDES_FOLD_MAX_DEPTH` | `0` | Inline nesting cap of a recurse folded into a reduce (that fold recurses on the device stack, one frame per tree level): past it the child is spawned as a task, which folds again from depth 0, so unbounded-depth recursions cannot overflow the stack. 0 = no cap. Opt-in: the capped fold carries its context and depth in every frame (+16 registers in the generic task kernels, 25-35% slower fold-bound fib / tree recursions on d4067). Folds into a `.close()` are iterative and need no cap. |
| `ANDES_FOLD_STACK_BYTES` | `1024` | Per-thread budget (local memory) of the pending-children stack of a recurse folded into a `.close()`, or of a folding `.saturate` frontier; it holds `max(1, min(64, bytes / item size))` children. A child that does not fit is spawned as a task. |
| `ANDES_FRONTIER_GROWTH_FACTOR` | `4` | Frontier growth headroom: once a round has outgrown the capacity hint, the controller keeps room for this many times the previous round's entries before every round. A round that outgrows its room pauses, grows and resumes; nothing is dropped. |
| `ANDES_FRONTIER_GROW_WARN` | `1` | When a frontier's round outgrows the capacity its `.frontier(..., capacity)` functor gave, `Executor::wait()` (and so `launch_tasks()`) prints one warning per launch on stderr: pass a larger capacity to avoid growth and pause / resume costs. The flag is raised by the frontier controller only (the frontier kernel is unchanged) in mapped host memory, so the check costs no copy. `andes::frontier_grow_warnings()` counts the warnings printed. 0 = never warn. |
| `ANDES_FRONTIER_SPILL_RESERVE_BYTES` | `64 MiB` | Frontier spill reserve, in 1 MiB chunks allocated from Gallatin outside the frontier kernel. One reserve is shared (and reused) by the program's frontiers; one that finds it in use gets its own. It holds the children of in-flight entries when a round pauses; the controller tops it up to twice any round's spill, up to 1 GiB. A round that outgrows it traps with a message naming this setting. |
| `ANDES_FRONTIER_INITIAL_POOL_ENTRIES` | `65536` | Growth room for a frontier's seed round when its capacity hint is smaller than this. |
| `ANDES_ROUND_TRACE` | undefined | Enable the flow profiler without `ANDES_STATS`. |
| `ANDES_TRACK_SITES` | `4096` | With `ANDES_TRACK_ALLOCS`, size of the call-site table used to group leaks. |
| `ANDES_FRAMEWORK_REGISTRY_CAPACITY` | `65536` | Capacity of the framework-allocation registry (in-flight `TaskPath` / `SubTaskPath` / `DeviceFuture` objects per drain). |
| `ANDES_REDUCE_BLOCKS_PER_SM` | `256` | Grid cap for large single-task and reduce kernels: at most `num_SMs x` this many blocks. |
| `ANDES_WAVE_SINGLE_VIA_MULTI` | `1` | Run single-function waves with a light or static selector on the multi-function wave machinery. `0` restores the older batched path. |
| `ANDES_GALLATIN_SEGMENT_BYTES` | `16 MiB` | Gallatin segment size. |
| `ANDES_GALLATIN_MIN_BYTES` | `16` | Smallest Gallatin slice. |
| `ANDES_GALLATIN_MAX_BYTES` | `4096` | Largest Gallatin slice; larger requests use Gallatin's block path. |

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ANDES_STATS_QUIET` | unset | Non-zero: suppress the per-launch stats output (exit report still printed). Needs `ANDES_STATS`. |
| `ANDES_STATS_CSV` | unset | Path to write the flow profiler's raw timeline. Needs `ANDES_STATS`. |
| `ANDES_NO_PRELOAD` | unset | Non-zero: do not preload executor kernels when the executor is built (restores CUDA lazy loading on the first launch). |
| `ANDES_AUTOTUNE_MODE` | `full` | `linear` makes `.submit_autotune()` use coordinate descent instead of the full sweep. |
| `ANDES_AUTOTUNE_WARMUP` | `1` | Untimed runs per candidate (overridden by `AutotuneOpts::warmup`). |
| `ANDES_AUTOTUNE_TIMED` | `3` | Timed runs per candidate (overridden by `AutotuneOpts::timed`). |
| `ANDES_AUTOTUNE_JOBS` | hardware threads | Parallel JIT compile jobs; falls back to `SLURM_CPUS_PER_TASK`, then the hardware thread count. |
| `ANDES_AUTOTUNE_CACHE_DIR` | `$HOME/.cache/andes_autotune` | Where autotune winners are cached. |
| `ANDES_AUTOTUNE_NO_CACHE` | unset | If set, ignore and do not write the winner cache. |
| `TMPDIR` | `/tmp` | Location of the autotuner's temporary JIT files. |
