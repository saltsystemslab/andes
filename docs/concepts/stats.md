# Performance Stats

Andes can record per-round execution metrics (task counts, timing, allocator usage) and a timeline of every launch. Use them to see how work spreads across rounds, where a flow's wall time goes, and whether a change had the intended effect.

## Enabling stats

`ANDES_STATS` is a CMake option that adds the `ANDES_STATS` compile definition to every target linking `andes::andes`:

```bash
cmake .. -DANDES_STATS=ON          # or: cmake --preset stats
cmake --build . --parallel
```

Without it, all stats code is compiled out.

## What happens automatically

With `ANDES_STATS` defined, every `launch_tasks()` (more precisely, the `wait()` at its end) does three things after the GPU drains:

1. prints the executor report (`print_stats`, below);
2. prints a compact flow-profile block for that launch;
3. resets the per-round counters, so the next launch starts from zero.

A cumulative flow-profile report is printed once at program exit. Set `ANDES_STATS_QUIET=1` in the environment to suppress the per-launch output; the exit report is still printed.

## Executor report

The report contains, in order:

- a per-group breakdown of each flow submitted since the last report: for each fused group, which kernel it dispatches and that kernel's occupancy;
- totals: executor rounds, CDP2 kernel launches, tasks issued, deferred frees drained;
- a per-round table (tasks, clocks, alloc segments, deferred frees);
- Gallatin allocator statistics (`print_global_stats()`);
- the occupancy report described in [Occupancy](occupancy.md).

```
=== Andes Stats ===
  Executor rounds      : 4
  CDP2 kernel launches : 12
  Total tasks issued   : 100003
  ...
    Round    1:   100000 tasks,      8234567 clocks,      0 alloc segments,        0 deferred frees
```

The per-round alloc-segment column needs a Gallatin segment walk in the controller, which inflates measured controller time. It is off by default; compile with `-DANDES_STATS_SEGMENTS=1` to enable it.

Per-round data is kept for at most `ANDES_STATS_MAX_ROUNDS` rounds (default 4096; override with a compile definition).

### Calling the report functions directly

The functions are static members of the executor type and take the device executor pointer:

```cpp
using Exec = andes::runtime::executor_type;      // andes::Executor<> by default

#ifdef ANDES_STATS
Exec::print_stats(rt.executor());                // print now
Exec::dump_stats(rt.executor(), "stats.csv");    // per-round CSV
Exec::reset_stats(rt.executor());                // clear counters
#endif
```

Because `launch_tasks()` already prints and resets, call `dump_stats` from code that drives the executor with `launch_tasks_async()` and reads the counters before `wait()`, or use the flow profiler's CSV output instead. The CSV header is:

```csv
round,tasks,clocks,alloc_segments,deferred_frees
```

## Flow profiler

The flow profiler (`include/andes/utils/flow_profile.cuh`) is part of `ANDES_STATS`. It reports latency rather than counts:

- GPU busy vs. idle time over each `launch_tasks()`, from begin/end timestamps of sampled blocks of every executor kernel. Kernels that run user work (process, typed, dispatch, wave, frontier) count as busy; controller, cleanup and queue-drain kernels count as framework time.
- Each idle gap, labelled by the user-kernel classes before and after it and the framework activity inside it (controller round, cleanup chain, holder-queue drain, free-queue drain).
- Executor rounds, including drain-only rounds; `defer()` call sites; allocator call sites on single-task (critical-path) rounds with their latency.
- Host time in `submit()` / `launch_tasks()` not covered by device time.

The device cost is a few atomics and ring-buffer writes per sampled block.

| Knob | Kind | Effect |
|---|---|---|
| `ANDES_STATS_QUIET=1` | environment | Suppress the per-launch executor report and profile block. |
| `ANDES_STATS_CSV=<path>` | environment | Write the raw timeline events to `<path>`. |
| `ANDES_STATS_TASKTIME` | compile definition | Per-round count, mean, max and log2 histogram of task `run()`, allocator calls and queue `add_task`, to separate imbalance in user code from allocator or enqueue contention. Diagnostic; adds overhead. Implies `ANDES_STATS_EXACT_END`. |
| `ANDES_STATS_EXACT_END` | compile definition | Record the exit time of every thread instead of every block's thread 0. |
| `ANDES_ROUND_TRACE` | compile definition | Enable the flow profiler without the rest of `ANDES_STATS`. |
| `ANDES_STATS_MAX_ROUNDS` | compile definition | Rounds kept in the executor's per-round arrays (default 4096). |
| `ANDES_STATS_SEGMENTS=1` | compile definition | Record Gallatin segments per round (slow). |

Compile definitions are passed through `CMAKE_CUDA_FLAGS`, for example `-DCMAKE_CUDA_FLAGS="-DANDES_STATS_TASKTIME"`. See [Build & environment reference](../reference/configuration.md).

## Interpreting the data

### Round structure

A typical execution shows:

- **Round 0**: a few seed tasks (often 1);
- **middle rounds**: the bulk of the work, such as `for_each` expansions and fused transform chains;
- **final rounds**: reducer finalization and result propagation.

Many rounds with very few tasks indicate serialization: work that could run in parallel is being sequenced through futures, subflows or `close()` barriers. The flow profiler's single-task-round and idle-gap tables show what those rounds cost.

### Clock cycles

Clock values are raw `clock64()` deltas measured on the GPU. They include all kernel execution within a round (task processing, cleanup, holder-queue draining). Clock rates vary with the GPU boost state, so compare rounds within one run rather than across machines.

## ANDES_STATS_ADD / ANDES_STATS_INC

For custom instrumentation in framework code, `ANDES_STATS_INC(field)` and `ANDES_STATS_ADD(field, value)` atomically update a stats field of the executor (they expect a variable named `executor` in scope). Without `ANDES_STATS` they compile to nothing.

## See also

- [Occupancy & Shared Memory](occupancy.md): per-kernel occupancy report, the CDP shared-memory penalty, and `.smem<N>()`
- [Architecture](architecture.md): how rounds and queues work
- [Debugging](debugging.md): runtime assertions
- [Build & environment reference](../reference/configuration.md)
