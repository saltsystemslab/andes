# Andes

[![Compile](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-compile.json)](https://github.com/SaltSystemsLab/andes/commits/main)
[![Bench](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-bench.json)](https://github.com/SaltSystemsLab/andes/commits/main)
[![Sanitizer](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-sanitizer.json)](https://github.com/SaltSystemsLab/andes/commits/main)

![Andes Logo](logo.jpg)

**A library for recursive, on-the-fly task graph construction on GPUs.**

Andes brings functional programming patterns to GPU computing. You describe a pipeline on the host like any task-graph framework — but Andes can also grow that graph at runtime: tasks discover and spawn new work on the fly, directly on the device, without returning to the CPU.

## Why Andes?

Most task-graph frameworks — CUDA Graphs, [CUDASTF](https://github.com/NVIDIA/cccl), and Andes included — let you assemble a graph on the host. Where Andes stands out is that the graph doesn't have to be fully known up front: tasks construct new pieces of it incrementally and discover them on the fly as work executes. `recurse()` lets a task re-submit itself to grow a computation to data-dependent depth, and `device_subflow()` builds and launches an entirely new flow from inside a running task — both with no host round-trip.

This means:
- **On-the-fly graph growth** — Tasks discover and spawn new work at runtime via `recurse()` and `device_subflow()`, no host involvement
- **Recursive nesting** — Subflows within loops within subflows, to arbitrary depth
- **Automatic fusion** — Adjacent operations compile into single kernels
- **Functional composition** — Chain `.transform()`, `.filter()`, `.reduce()` into pipelines
- **No host round-trips** — The executor runs rounds on-device until all work drains

## Quick Example

Spawn 100 million tasks on the GPU and reduce them to a single value:

```cpp
#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>

using namespace andes;

runtime rt;   // executor + Gallatin allocator from one auto-sized budget

auto skynet = flow(rt)
    .for_each([]__device__(auto& ctx, int) { return DIMS<1>(100'000'000); })
    .transform([]__device__(auto& ctx, int) { return wrap(ctx.get_task_id()); })
    .reduce(sum_reducer<uint64_t>());

auto handle = skynet.finalize_with_result().submit(0);
rt.launch_tasks();
// handle.get() → 4,999,999,950,000,000 (sum of 0 to 99,999,999)
```

The `for_each` spawns 100M tasks dynamically. The `transform` and `reduce` are fused where possible. The executor processes everything in rounds on the GPU — `launch_tasks()` is the only host call. `andes::runtime` sizes the executor and the Gallatin allocator from one device-memory budget (pass `runtime_config{}.memory(bytes)` to set it); when `rt` falls out of scope, the executor and the Gallatin pool are released in that order.

## Nightly benchmark results

Regenerated every night on the SaltSystemsLab cluster (RTX PRO 6000, d4067) and
refreshed here automatically by the CI ([`neu-ci.yml`](neu-ci.yml),
[`benchmarks/ci_bench.cu`](benchmarks/ci_bench.cu)). Each operator runs
at several sizes next to the closest standard implementation of the same work
(CUB, a hand-written kernel, a host launch loop, `cudaMemcpy`); "% of baseline"
is baseline time / Andes time, so 100% is parity. Raw rows and the nightly
history are in [`results/`](results/).

### Operators: where to look
<!--neu-ci:op_summary start-->
| op | family | n | Melem/s | baseline | % of baseline | vs last run | check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deterministic_aggregate | reduction | 8M | 32 | cub::DeviceSelect | 0% | -0% | MISMATCH |
| deterministic_reduce | reduction | 8M | 270 | cub::DeviceReduce | 0% | -0% | ok |
| no_fuse | elementwise | 8M | 342 | fused flow | 0% | +0% | ok |
| while_loop | control | 2K | 1 | hand kernel | 1% | +0% | MISMATCH |
| aggregate | reduction | 8M | 1,987 | cub::DeviceSelect | 1% | -3% | ok |
| subflow | control | 2K | 6 | cub::DeviceReduce | 3% | +8% | ok |
| top_k_comparator | group | 128M | 1,865 | cub::DeviceRadixSort | 9% | +0% | ok |
| launch_overhead | overhead | 1 | 0 | one kernel launch | 18% | +0% | ok |
| for_each | elementwise | 128M | 107,529 | hand kernel | 29% | +0% | ok |
| transform | elementwise | 128M | 52,311 | hand kernel | 29% | -0% | ok |
| sort_comparator | group | 128M | 1,828 | cub::DeviceMergeSort | 34% | +0% | ok |
| wave | control | 4M | 289,381 | host launch loop | 85% | +0% | ok |
| sort | group | 128M | 18,338 | cub::DeviceRadixSort | 87% | -0% | ok |
| sort_desc | group | 128M | 18,376 | cub::DeviceRadixSort | 87% | -0% | ok |
| load | data | 64M | 12,607 | cudaMemcpy | 90% | +0% | ok |
| scan | group | 128M | 163,009 | cub::DeviceScan | 90% | -0% | ok |
| reduce | reduction | 128M | 171,400 | cub::DeviceReduce | 91% | +1% | ok |
| filter | elementwise | 128M | 171,373 | cub::DeviceReduce | 92% | +0% | ok |
| sort_u64 | group | 128M | 9,791 | cub::DeviceRadixSort | 92% | -0% | ok |
| top_k | group | 128M | 19,680 | cub::DeviceRadixSort | 94% | -0% | ok |
| reduce_by_key | group | 128M | 23,041 | cub sort + ReduceByKey | 122% | +1% | ok |
| aggregate_by_key | reduction | 8M | 513 | - | - | -0% | ok |
| recurse | control | 4.2M | 299 | - | - | +0% | ok |
| frontier | control | 4.2M | 7,917 | - | - | +3% | ok |

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:op_summary end-->

<!--neu-ci:ops_targets start-->
![ops_targets](results/ops_targets.png)

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:ops_targets end-->

### Operators: throughput vs size
<!--neu-ci:ops_scaling start-->
![ops_scaling](results/ops_scaling.png)

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:ops_scaling end-->

### Operators: trend
<!--neu-ci:ops_trend start-->
![ops_trend](results/ops_trend.png)

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:ops_trend end-->

### Throughput scaling — `for_each → transform → reduce`
<!--neu-ci:throughput_scaling start-->
![throughput_scaling](results/throughput_scaling.png)

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:throughput_scaling end-->

### Device-side task spawn throughput
<!--neu-ci:spawn_throughput start-->
![spawn_throughput](results/spawn_throughput.png)

_updated 2026-12-22 14:49 UTC_
<!--neu-ci:spawn_throughput end-->

## Features

### Core Operations

- **transform** — Map values through device functions
- **filter** — Keep values matching predicates
- **reduce** — Parallel reduction with a simplified wrapper API
- **aggregate** — Collect values into device vectors
- **aggregate_by_key** — Group values by key into an on-device hash table
- **scan / sort / reduce_by_key** — Prefix scan, stable radix sort and keyed reduction over the tasks of a `for_each`
- **deterministic_reduce / deterministic_aggregate** — Bitwise-reproducible reduction and ordered collection
- **for_each** — Dynamic parallel task spawning
- **close** — Barrier that forwards one task once every task of the stage has finished
- **carry / readd** — Set values aside and re-attach them a few stages later
- **load** — Copy a buffer chosen at run time into device memory mid-flow
- **recurse** — Self-referential task submission for divide-and-conquer (with `.saturate<W>()` auto-coarsening)
- **subflow** — Nested asynchronous flows
- **device_subflow** — Construct and launch flows entirely on-device
- **while_loop** — Conditional iteration on device
- **wave / frontier** — Device-side iteration without executor round-trips: single- and multi-function waves, and double-buffered frontiers for graph traversal
- **block/tile** — Cooperative thread group control

### System Capabilities

- **Task fusion** — Adjacent transforms and filters compile into single kernels
- **DeviceFutures** — Asynchronous result coordination across tasks
- **Gallatin allocator** — Fast device-side memory management
- **Compile-time type deduction** — Result types inferred through the flow chain
- **Autotuning** — `.submit_autotune()` JIT-compiles and times block-size variants in-process
- **Performance stats** — Per-round task counts and timing, plus a flow timeline profiler (`ANDES_STATS`)
- **Memory-safety modes** — Opt-in red-zone poisoning and valgrind-style leak tracking, both designed for bugs that `compute-sanitizer` cannot catch through Gallatin's pool

## Getting Started

### Prerequisites

- CUDA 12.8 or later
- CMake 3.18+
- C++20 compatible host compiler
- Python 3 (build tooling + autotune JIT driver)
- NVIDIA GPU with compute capability 7.0+

### Build

```bash
git clone https://github.com/SaltSystemsLab/andes.git
cd andes
mkdir build && cd build
cmake ..
cmake --build . --parallel
```

For a sanitizer or debug configuration, use a [CMake preset](#cmake-presets):

```bash
cmake --preset dev-sanitizer
cmake --build --preset dev-sanitizer
```

### Run Examples

Examples build by default. The `examples/` directory is organised as a chain — start at the top, each one introduces one new concept:

1. [`simple_transform_chain`](examples/simple_transform_chain.cu) — the minimal flow: two transforms, finalize, submit, launch. Your starting template.
2. [`lambda_pipeline`](examples/lambda_pipeline.cu) — the same shape but every functor is a `__device__` lambda. Shows the terser style most code uses.
3. [`multi_value_operations`](examples/multi_value_operations.cu) — stages emitting and consuming `CudaTuple` with multiple values.
4. [`filter_example`](examples/filter_example.cu) — `.filter()` predicates and how they fuse with adjacent transforms.
5. [`for_each_parallel`](examples/for_each_parallel.cu) — `.for_each()` dynamically spawning N child tasks via `DIMS<1>(N)`.
6. [`reduce_sum`](examples/reduce_sum.cu) — `.reduce()` with a `ReducerWrapper<SumReducer>` struct and result retrieval.
7. [`lambda_custom_reducer`](examples/lambda_custom_reducer.cu) — custom reducers built from three captureless functor structs via `make_reducer` when the canned ones don't fit.
8. [`aggregate_collect`](examples/aggregate_collect.cu) — `.aggregate()` collecting flow output into a device-side `ConcurrentVector`.
9. [`subflow_basic`](examples/subflow_basic.cu) — nesting a pre-built `Flow` as a single stage.
10. [`while_loop_basic`](examples/while_loop_basic.cu) — `.while_loop()` re-enqueueing on-device until a predicate flips.
11. [`autotune_example`](examples/autotune_example.cu) — annotating operations with `.block_range<Min,Max>()` so `.submit_autotune()` can sweep block sizes at runtime via JIT.

Build one and run it:

```bash
cmake --build build --target simple_transform_chain
./build/examples/simple_transform_chain
```

`assertions_example`, `print_flow_structure`, and `print_flow_with_subflow` cover debugging-side concerns; see [`examples/README.md`](examples/README.md) for the full table.

### Run Tests

```bash
./run_tests.sh                  # full suite
./run_tests.sh --sanitizer      # full suite under compute-sanitizer memcheck
./run_tests.sh build/           # reuse an existing build dir
```

`run_tests.sh` builds whatever it needs and runs every test binary in `correctness_tests/`.

### Using Andes from Your CMake Project

Andes is a header-only `INTERFACE` library exposing the `andes::andes` target
(the bare `andes` name also works). Add it as a subdirectory (or pull it in via
FetchContent / CPM):

```cmake
add_subdirectory(third_party/andes)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE andes::andes)
```

Or install it once (`cmake -DANDES_INSTALL=ON …` then `cmake --install …`, which
bundles the `andes`, `gpu_error`, and Gallatin headers) and consume it with
`find_package`:

```cmake
find_package(andes REQUIRED)
target_link_libraries(my_app PRIVATE andes::andes)
```

Setting `CUDA_SEPARABLE_COMPILATION` and `-rdc=true` is required because Andes relies on CUDA dynamic parallelism — those flags are already applied to anything linking the `andes::andes` target.

## CMake Presets

The repo ships a `CMakePresets.json` with the configurations you actually want:

| Preset | What it gives you |
|---|---|
| `default` | Release build, no extras |
| `dev-debug` | Debug build + `-G -g` + `ANDES_DEBUG` assertions |
| `dev-sanitizer` | Debug + `ANDES_POISON` + `ANDES_TRACK_ALLOCS` for memory bug hunts |
| `release-profile` | Release + `-lineinfo` + ptxas register reporting |
| `stats` | Release + `ANDES_STATS` per-round task/timing stats |
| `autotune` | Release + `ANDES_AUTOTUNE` JIT config sweeps |

```bash
cmake --preset dev-debug
cmake --build --preset dev-debug
```

Build output goes to `build/<preset-name>/` so multiple configurations coexist.

### Debug Recipe Cheatsheet

| Symptom | Try |
|---|---|
| Memcheck flagged something weird inside a kernel | `cmake --preset dev-sanitizer` then re-run under `compute-sanitizer` |
| GPU memory keeps growing across iterations | `-DANDES_TRACK_ALLOCS=ON` → reports leaks grouped by file:line at shutdown |
| Want register/smem usage per kernel | `-DPTXAS_VERBOSE=ON` |
| Want to profile with NSight Compute | `cmake --preset release-profile` |
| Build node has no GPU | `-DGPU_ARCHS=90` (or 70, 80, etc. as appropriate) |

## Autotuning

Annotate operations with `.block_range<Min, Max>()`, then call
`.submit_autotune(args...)` instead of `.submit(args...).get()`. The driver
JIT-compiles one `.so` per candidate block size, runs each on a fresh
executor, picks the winner, and returns its result.

```cpp
auto f = flow(rt)
    .for_each(SpawnTasks{})
    .transform(HeavyCompute{}).block_range<1, 256>()
    .reduce(ReducerWrapper<SumReducer>{}).block_range<1, 256>()
    .finalize_with_result();

int result = f.submit_autotune(input);                 // full Cartesian
int r2     = f.submit_autotune_linear(input);          // coordinate descent
```

See [docs/autotuning.md](docs/autotuning.md) for the full guide.

## Documentation

```bash
pip install mkdocs mkdocs-cinder
mkdocs serve  # http://127.0.0.1:8000
```

The documentation covers:
- Installation and quick start
- Core concepts: flows, task execution, futures, device flows, waves and frontiers, architecture, memory safety
- Build and environment reference (CMake options, macros, environment variables)
- API reference with all operators
- Performance stats and debugging
- Working examples with source

## Project Structure

```
andes/
├── include/andes/         # Header-only library
│   ├── core/              # Flow system, tasks, executors
│   ├── operations/        # Reducers, aggregators
│   └── utils/             # Tuples, allocators, assertions
├── examples/              # Runnable single-file examples
├── correctness_tests/     # GTest suite
├── debug/                 # Memory-safety demo + internal repros/probes
├── demos/                 # Larger benchmark and demo programs
├── scripts/               # Autotuner, CI helpers
└── docs/                  # MkDocs documentation source
```

## Use Cases

Andes is designed for algorithms with irregular or data-dependent parallelism:

- **Graph traversal** — BFS, DFS, shortest paths
- **Adaptive refinement** — Mesh refinement, sparse operations
- **Recursive algorithms** — Divide-and-conquer, tree construction
- **Iterative solvers** — Convergence loops with dynamic work
- **Multi-stage pipelines** — Producer-consumer chains on device

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citation

If you use Andes in academic work, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button
for it).

## License

Andes is released under the BSD 3-Clause License. See [`LICENSE`](LICENSE) for the full text.

## Acknowledgments

Developed at the Salt Systems Lab.

Built on:
- CUDA Dynamic Parallelism (CDP2)
- [Gallatin GPU memory allocator](https://github.com/saltsystemslab/gallatin)
- Cooperative Groups API
