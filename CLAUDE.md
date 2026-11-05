# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What Andes Is

Andes is a header-only CUDA C++20 library for **device-side task graph construction**. Unlike CUDA Graphs or CUDASTF (which build graphs on the host), Andes tasks spawn new tasks directly on the GPU — subflows nest arbitrarily, transforms and filters fuse automatically, and the executor runs entirely on-device until all work drains. The host's only involvement is a single `launch_tasks()` call.

## Build & Test Commands

```bash
# Configure (from repo root)
mkdir -p build && cd build
cmake ..                        # Release by default
cmake .. -DCMAKE_BUILD_TYPE=Debug   # Adds -G -g for CUDA debugging

# Build all correctness tests in parallel
cmake --build . --parallel $(nproc) --target all_tests

# Build a single test
cmake --build . --parallel $(nproc) --target flow_chain_tests

# Run a single test binary
./correctness_tests/flow_chain_tests

# Run a single GTest case
./correctness_tests/flow_chain_tests --gtest_filter=FlowChainTest.FusionAllTrue

# Run full suite (builds + runs, optionally with compute-sanitizer)
cd ..
./run_tests.sh                     # all tests, no sanitizer
./run_tests.sh --sanitizer         # all tests with compute-sanitizer memcheck
./run_tests.sh build/              # use existing build dir (skips cmake)

# On the H200 cluster (sanitizer run — this is the CI gate)
./scripts/ci/submit_tests.sh --sanitizer
```

**CMake flags of note:**
- `-DANDES_DEBUG=ON` — enables `ANDES_DEBUG` assertions on device
- `-DANDES_STATS=ON` — enables per-round task count / timing stats
- `-DLINFO=ON` — adds `-lineinfo` for NSight Compute profiling
- `-DPTXAS_VERBOSE=ON` — prints register/smem usage per kernel
- `-DANDES_POISON=ON` — wraps every allocation with red zones; traps on
  out-of-bounds writes and use-after-free. See [Memory
  Safety](docs/concepts/memory-safety.md).
- `-DANDES_TRACK_ALLOCS=ON` — managed-memory leak tracker. Reports
  leaks (grouped by `__FILE__:__LINE__`), peak/live stats, and offers a
  `take_snapshot() / diff_against(snap)` API for bracketing tests.
  Traps on double-free / unknown-pointer-free.
- `-DGPU_ARCHS=90` — overrides the autodetect (which probes the local
  GPU). Useful when the build node has no visible GPU, e.g. an HPC
  login node. `-DGTEST_GPU_ARCHS` overrides it for the test binaries only.

Macros without a CMake option (e.g. `ANDES_STATS_TASKTIME`,
`ANDES_DISABLE_AUTOTUNE`) go through `-DCMAKE_CUDA_FLAGS="-D..."`. The full
list of options, macros and environment variables is in
[docs/reference/configuration.md](docs/reference/configuration.md).

## Architecture

### Execution Model

The executor keeps three rotating `MultiQueue`s (active / staging / freeing). Each `MultiQueue` has one bucket per task size: bucket `i` holds tasks with `2^i` threads per task, and `max_threads_per_task` sets the bucket count. Each round, the controller (`executor_main_kernel`) launches `process_tasks_kernel` (or a typed kernel) for every non-empty bucket. Running tasks may enqueue new tasks for the next round; tasks waiting on unready futures sit in the holder queue. The controller tail-launches itself each round until no work remains. Some statically simple typed stages chain their continuation directly without a controller round (`ANDES_STAGE_CHAIN`, `ANDES_CLOSE_DIRECT_SUBMIT` in `task_base.cuh`).

Key files:
- `include/andes/core/task_executor.cuh` — `Executor<TaskBase*>`, `process_tasks_kernel`, `launch_tasks()`
- `include/andes/core/task_queue.cuh` — per-step task queue
- `include/andes/core/multi_queue.cuh` — set of per-task-size queue buckets
- `include/andes/core/runtime.cuh` — `andes::runtime` / `runtime_config`: builds the executor and the Gallatin pool from one memory budget; `flow(rt)`, `rt.launch_tasks()`

### Flow Builder (Host Side)

`flow(rt)` (or `flow(executor_ptr)`) returns a `flow<...>` object. Each chained call (`.transform()`, `.filter()`, `.for_each()`, etc.) appends a typed `HolderChain` node at **compile time**. No GPU work happens until `.submit()`.

Key files:
- `include/andes/core/flow.cuh` — `Flow` class, all operator methods
- `include/andes/core/holder_chain.cuh` — compile-time chain of operation holders
- `include/andes/core/finalized_flow.cuh` — result of `.finalize()` / `.finalize_with_result()`
- `include/andes/core/task_path.cuh` — `fused_groups_type`, the adjacency-fusion grouping of the holder chain

### Task Fusion

Adjacent fusable operations (transforms, filters) are merged into a single kernel launch. Fusion eligibility is a `static constexpr bool fusable` on each operation holder. The compile-time `fusion()` pass (`flow.cuh`) groups maximal runs of fusable holders into `fused_groups_type` (`task_path.cuh`), and each group runs as one `FlowTask` without intermediate queue hops.

### Device-Side Operations

Each operation type in `include/andes/operations/` and `include/andes/core/` implements a task that runs inside `process_tasks_kernel`:
- **transform / filter** — `FlowTask` wrapping a user functor; fusable
- **for_each** — spawns N child tasks via `DIMS<1>(N)`; not fusable
- **reduce** — `ReducerWrapper<R>` with tree reduction; final result via `DeviceFuture`
- **aggregate / aggregate_by_key** — collect into `ConcurrentVector` / hash table
- **subflow / device_subflow** — nest an entire `Flow` as a task
- **while_loop** — conditional re-enqueue on device
- **recurse** — self-referential task submission
- **scan / sort / reduce_by_key** — whole-group primitives over the logical tasks of a `for_each` (look-back scan, LSD radix sort, hash reduce-by-key); v1 requires block size 1 and a terminating `close()`. Implemented in `task.cuh`.
- **wave / frontier** (`core/wave.cuh`, `core/frontier.cuh`) — device-side iteration via CDP2 tail launch. `wave(F, sel)`, `wave(A, a_sel, B, b_sel, ...)` and `wave(wave_phases(...), schedule)`; each wave function gets its own phase kernel and a one-warp issuer batches launches. Single light/static waves route through the multi-function path (`ANDES_WAVE_SINGLE_VIA_MULTI`). See docs/concepts/wave-frontier.md.

### Memory

All device-side allocation goes through **Gallatin** (a fast segregated-fit GPU allocator, pulled via CPM from `saltsystemslab/gallatin`). Gallatin's `boot_shared_block_container` kernels are wrapped in an anonymous namespace upstream so compute-sanitizer doesn't flag them as duplicate-symbol entries when multiple TUs include gallatin.cuh.

- `include/andes/utils/global_allocator.cuh` — `init_global_allocator()` / `free_global_allocator()`, `global_malloc` / `global_free`; thin wrapper around Gallatin (geometry via `ANDES_GALLATIN_*_BYTES`)
- `include/andes/utils/smem_allocator.cuh` — per-block shared-memory bump allocator passed into kernels as `smem_bytes`
- `include/andes/utils/concurrent_vector.cuh` — lock-free append-only device vector (used by aggregate)
- `include/andes/utils/local_vector.cuh` — per-task scratch vector
- `include/andes/utils/alloc_tracker.cuh` — opt-in leak tracker (`ANDES_TRACK_ALLOCS`); managed-memory hash table keyed by pointer, stamps each allocation with file/line/seq. Provides `report_leaks()`, `take_snapshot()`, `diff_against()`.
- `include/andes/utils/framework_registry.cuh` — managed-memory list that the executor's long-lived allocations (`TaskPath`, `SubTaskPath`, `DeviceFuture`) register into. Drained at host-side flow boundaries (`TaskPath::copy_to_device`, `free_global_allocator`, atexit) so by-design "leaks" are reclaimed without per-task hot-path cost.

### Memory safety modes

Two opt-in debug-only systems for catching memory bugs `compute-sanitizer` cannot see (because Gallatin's pool keeps everything mapped):

- `-DANDES_POISON=ON` — red zones around every allocation, `0xDF` use-after-free fill, traps on OOB / corruption.
- `-DANDES_TRACK_ALLOCS=ON` — valgrind-style leak tracker with file:line capture, peak/live stats, atexit safety net, snapshot/diff API, double-free traps.

`__builtin_FILE() / __builtin_LINE()` defaults on `global_malloc` / `global_free` capture the call site without any preprocessor macros, so they don't collide with Gallatin's own `global_malloc(uint64_t)` symbol.

Documented in [docs/concepts/memory-safety.md](docs/concepts/memory-safety.md). A runnable demo that exercises every detection path is at [debug/memory_safety_demo.cu](debug/memory_safety_demo.cu).

### Futures

`DeviceFuture<T>` coordinates async results across tasks without returning to the host. Reduce and aggregate operations write their output into a future; callers block on-device until it resolves.

- `include/andes/core/future.cuh`

### Context

Every device functor receives a `Context&` as its first argument. The context provides `ctx.get_task_id()`, `ctx.get_coords()`, team accessors, `ctx.subtask(F{}, args...)` (inside `recurse`), and shared-memory allocation (`ctx.allocate()`; `ctx.smem_alloc_block()` only in `.block<N>()` stages with N > 1, enforced by `static_assert`). The concrete context type depends on the operator (e.g. `TaskPathContext`, `WaveContext`, `FrontierContext`) and is constructed by the executor inside `process_tasks_kernel`.

## Test Structure

Each test has three layers:

1. **`correctness_tests/foo_tests.cpp`** — GTest file; uses a `::testing::Test` fixture that calls `andes_init()` / `andes_close()` in `SetUpTestSuite` / `TearDownTestSuite`. Wrappers boot the allocator through `andes_test_init_global_allocator()` (`static_test_lib/gallatin_allocator_inst.h`).

2. **`correctness_tests/static_test_lib/foo_wrapper.cu`** — CUDA translation unit; instantiates the concrete `Executor<...>` type and implements the test functions called by the GTest file. Isolating template instantiation here keeps compile times manageable.

3. **`correctness_tests/static_test_lib/foo_wrapper.h`** — declares the C-linkage test functions.

**Adding a new test:**
1. Create `correctness_tests/foo_tests.cpp`, `static_test_lib/foo_wrapper.cu`, `static_test_lib/foo_wrapper.h`
2. Add `ConfigureTestExecutable(foo_tests ...)` to `correctness_tests/CMakeLists.txt`
3. Add `gtest_discover_tests(foo_tests)` and `foo_tests` to the `add_dependencies(all_tests ...)` block
4. Add `"foo_tests"` to `TEST_TARGETS` in `run_tests.sh`

## Useful Utilities

- `include/andes/utils/dims.cuh` — `DIMS<N>(count)` helper for specifying task dimensions in `for_each`
- `include/andes/utils/tuple.cuh` — `CudaTuple<Ts...>` and `wrap(...)` used as the return type of all device functors
- `include/andes/utils/andes_assert.cuh` — `andes_assert(cond, ...)` for device-side assertions (active under `ANDES_DEBUG`)
- `include/andes/utils/andes_stats.cuh` — `ANDES_STATS_INC` macros; under `ANDES_STATS` every `launch_tasks()` prints and resets the stats
- `include/andes/utils/flow_profile.cuh` — flow timeline profiler (part of `ANDES_STATS`; `ANDES_STATS_QUIET`, `ANDES_STATS_CSV`, `ANDES_STATS_TASKTIME`)
- `include/andes/utils/submit_autotune.cuh` — JIT autotune driver behind `.submit_autotune()` / `.submit_autotune_full()` / `.submit_autotune_linear()`
