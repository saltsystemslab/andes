# Andes Autotuning Guide

## Overview

Andes includes an external autotuning system that finds optimal block sizes for flow operations. Block sizes affect GPU occupancy, cache behavior, and atomic contention — the optimal values depend on your hardware and workload.

## Quick Start

### 1. Annotate tunable operations

Use `block_range<Min, Max>()` on any operation:

```cpp
auto pipeline = flow(executor)
    .for_each(SpawnTasks{})
    .transform(HeavyCompute{}).block_range<1, 256>()
    .filter(MyFilter{}).block_range<1, 256>()
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>());
```

Both styles work:
- **Flow method**: `.transform(F{}).block_range<1, 256>()`
- **Op builder**: `.transform(op(F{}).block_range<1, 256>())`

Max block size is capped at `ExecutorBlockSize` (default 256) — a compile error is raised if exceeded.

### 2. Guard result retrieval

When autotuning, the flow may be truncated. Guard `handle.get()`:

```cpp
auto handle = finalized.submit(0);
executor->launch_tasks();

#ifndef ANDES_AUTOTUNE
auto result = handle.get();
#endif
```

### 3. Run the autotuner

```bash
python3 scripts/autotune.py \
    --source-dir /path/to/andes \
    --target autotune_example \
    --run ./examples/autotune_example
```

The `--run` path is relative to each build directory (auto-prepended). Or use `{build}` placeholder:
```bash
--run "{build}/examples/autotune_example"
```

### 4. Apply results

The autotuner prints CMake flags to stdout:

```bash
# Capture and apply in one line:
FLAGS=$(python3 scripts/autotune.py --source-dir .. --target my_app --run ./my_app)
cmake .. -B build $FLAGS && cmake --build build -j
```

## Strategies

### Linear (default)

Tunes one step at a time. Fast, may miss cross-step interactions.

```bash
python3 scripts/autotune.py \
    --source-dir .. --target my_app --run ./my_app
```

- **Compilations**: N × K (N tunable steps, K candidates per step)
- Uses `ANDES_TUNE_STOP_AFTER_STEP` to isolate each step

### Grid

Tries all combinations. Finds the global optimum.

```bash
python3 scripts/autotune.py \
    --source-dir .. --target my_app --run ./my_app \
    --strategy grid --nthreads 16
```

- **Compilations**: K^N (all combinations)
- Single cmake configure generates all targets in one build directory
- N threads build individual targets in parallel (shared object files)
- 1 GPU runner thread benchmarks targets as they complete
- Build and run overlap — GPU stays busy while next targets compile

**Example**: 4 tunable steps × range [1, 32] = 6 candidates each = 1296 combinations

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source-dir` | required | Path to andes source (CMakeLists.txt) |
| `--target` | required | CMake build target name |
| `--run` | required | Exe path relative to build dir |
| `--strategy` | `linear` | `linear` or `grid` |
| `--nthreads` | `8` | Parallel build threads |
| `--runs` | `3` | Benchmark runs per candidate (median taken) |
| `--cmake-args` | `""` | Extra CMake arguments |
| `--tmp-dir` | `/tmp/andes_autotune` | Temporary build directory |

## How It Works

### Compile-time machinery

1. `block_range<Min, Max>()` stores the range on the holder
2. `ResolveBlockSize<StepIndex, Default, Min, Max>` checks `ANDES_TUNE_STEP_N_BLOCK` macros
3. If the macro is set (non-zero), it overrides the block size; otherwise uses Min
4. `ANDES_TUNE_STOP_AFTER_STEP=K` truncates the flow at holder K before injection/fusion

### Metadata emission

When compiled with `-DANDES_AUTOTUNE=ON`, `finalize()` prints JSON:

```
ANDES_AUTOTUNE_BEGIN
{"steps":[
  {"index":0,"op":"FOR_EACH","block":1,"tunable":false},
  {"index":1,"op":"TRANSFORM","block":1,"tunable":true,"min_block":1,"max_block":256}
]}
ANDES_AUTOTUNE_END
```

### Timing

`launch_tasks()` emits wall-clock timing when `ANDES_AUTOTUNE` is defined:

```
ANDES_AUTOTUNE_TIME_MS 1.2345
```

### Step isolation

In linear mode, `ANDES_TUNE_STOP_AFTER_STEP=K` truncates the flow to holders 0..K before metadata injection and fusion. This isolates the tuned step from downstream operations, ensuring consistent measurement regardless of block size.

### Grid architecture

```
┌─────────────────────────────────────────────┐
│  Single CMakeLists.txt (1296 targets)       │
│  One cmake configure                        │
└─────────────┬───────────────────────────────┘
              │
    ┌─────────┴─────────┐
    │  Build threads (N) │
    │  cmake --build     │
    │  --target tune_X   │──→ ┌──────────────┐
    │  --target tune_Y   │──→ │  Run queue   │
    │  --target tune_Z   │──→ │              │
    └────────────────────┘    └──────┬───────┘
                                     │
                              ┌──────┴───────┐
                              │  GPU runner  │
                              │  (1 thread)  │
                              │  Serial exec │
                              └──────────────┘
```

## CMake Integration

```cmake
option(ANDES_AUTOTUNE "Enable autotune metadata + timing" OFF)

# Per-step overrides (set by autotune.py):
# ANDES_TUNE_STEP_0_BLOCK through ANDES_TUNE_STEP_15_BLOCK

# Flow truncation:
# ANDES_TUNE_STOP_AFTER_STEP
```

## Tips

- **Narrow ranges** to reduce combinations: `block_range<16, 256>()` = 5 candidates vs 9 for `<1, 256>`
- **Use linear first**, then grid with narrower ranges based on results
- **`--nthreads`** controls build parallelism — match to CPU cores
- **`--runs 1`** for quick exploration, `--runs 5` for final measurement

## Limitations

- Up to 16 tunable steps (configurable in `autotune.cuh`)
- Block sizes searched as powers of 2
- Max block size capped at `ExecutorBlockSize`
- `device_subflow` functors must have explicit return types (not `auto`)
- Grid search scales exponentially — use linear for many tunable steps
