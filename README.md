# Andes

[![Compile](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-compile.json)](https://github.com/SaltSystemsLab/andes/commits/main)
[![Tests](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-tests.json)](https://github.com/SaltSystemsLab/andes/commits/main)
[![Sanitizer](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/huntermBerkeley/ac1c55731000aa38d142a10b35d3ea18/raw/andes-sanitizer.json)](https://github.com/SaltSystemsLab/andes/commits/main)

![Andes Logo](logo.jpg)

**A library for recursive, device-side task graph construction on GPUs.**

Andes brings functional programming patterns to GPU computing. Where existing frameworks require the host to build task graphs, Andes constructs and schedules work entirely on the device — tasks spawn tasks, subflows nest arbitrarily, and the entire execution proceeds without returning to the CPU.

## Why Andes?

Traditional GPU programming requires the host to orchestrate every kernel launch. Even recent task-graph frameworks (CUDA Graphs, cuDAST/F) build their graphs on the host side. Andes takes a different approach: the task graph is constructed incrementally on the device as work executes.

This means:
- **Device-side graph construction** — Tasks create new tasks without host involvement
- **Recursive nesting** — Subflows within loops within subflows, to arbitrary depth
- **Automatic fusion** — Adjacent operations compile into single kernels
- **Functional composition** — Chain `.transform()`, `.filter()`, `.reduce()` into pipelines
- **No host round-trips** — The executor runs rounds on-device until all work drains

## Quick Example

Spawn 100 million tasks on the GPU and reduce them to a single value:

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/andes_system.cuh>
#include <andes/operations/reducer_wrapper.cuh>

using namespace andes;
using MyExecutor = Executor<GpuTaskBase*>;

AndesSystem<MyExecutor> sys;

auto skynet = flow(sys.executor)
    .for_each([]__device__(auto& ctx, int) { return DIMS<1>(100'000'000); })
    .transform([]__device__(auto& ctx, int) { return wrap(ctx.get_tid()); })
    .reduce(ReducerWrapper<SumReducer>{});

auto handle = skynet.finalize_with_result().submit(0);
sys.executor->launch_tasks();
// handle.get() → 4,999,999,950,000,000 (sum of 0 to 99,999,999)
```

The `for_each` spawns 100M tasks dynamically. The `transform` and `reduce` are fused where possible. The executor processes everything in rounds on the GPU — `launch_tasks()` is the only host call.

## Features

### Core Operations

- **transform** — Map values through device functions
- **filter** — Keep values matching predicates
- **reduce** — Parallel reduction with a simplified wrapper API
- **aggregate** — Collect values into device vectors
- **for_each** — Dynamic parallel task spawning
- **subflow** — Nested asynchronous flows
- **device_subflow** — Construct and launch flows entirely on-device
- **while_loop** — Conditional iteration on device
- **block/tile** — Cooperative thread group control

### System Capabilities

- **Task fusion** — Adjacent transforms and filters compile into single kernels
- **DeviceFutures** — Asynchronous result coordination across tasks
- **Gallatin allocator** — Fast device-side memory management
- **Compile-time type deduction** — Result types inferred through the flow chain
- **Autotuning** — External tool for finding optimal block sizes per operation
- **Performance stats** — Per-round task counts, timing, and allocator metrics
- **Memory-safety modes** — Opt-in red-zone poisoning and valgrind-style leak tracking, both designed for bugs that `compute-sanitizer` cannot catch through Gallatin's pool

## Getting Started

### Prerequisites

- CUDA 11.8 or later
- CMake 3.18+
- C++20 compatible host compiler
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

Examples build by default. From the build directory:

```bash
./examples/simple_transform_chain
./examples/reduce_sum
./examples/while_loop_basic
```

The `examples/` directory contains runnable programs covering transforms, filters, reductions, subflows, while loops, aggregation, assertions, lambda reducers, multi-value pipelines, and autotuning. See [`examples/README.md`](examples/README.md) for the full list.

### Run Tests

```bash
./run_tests.sh                  # full suite
./run_tests.sh --sanitizer      # full suite under compute-sanitizer memcheck
./run_tests.sh build/           # reuse an existing build dir
```

`run_tests.sh` builds whatever it needs and runs every test binary in `correctness_tests/`.

### Using Andes from Your CMake Project

Andes is a header-only `INTERFACE` library. Add it as a subdirectory (or pull it in via FetchContent / CPM) and link against the `andes` target:

```cmake
add_subdirectory(third_party/andes)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE andes)
```

Setting `CUDA_SEPARABLE_COMPILATION` and `-rdc=true` is required because Andes relies on CUDA dynamic parallelism — those flags are already applied to anything linking the `andes` target.

## CMake Presets

The repo ships a `CMakePresets.json` with the configurations you actually want:

| Preset | What it gives you |
|---|---|
| `default` | Release build, no extras |
| `dev-debug` | Debug build + `-G -g` + `ANDES_DEBUG` assertions |
| `dev-sanitizer` | Debug + `ANDES_POISON` + `ANDES_TRACK_ALLOCS` for memory bug hunts |
| `release-profile` | Release + `-lineinfo` + ptxas register reporting |
| `autotune` | Release + `ANDES_AUTOTUNE` (for `scripts/autotune.py`) |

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

Andes includes an autotuner that searches for optimal block sizes per operation:

```cpp
auto pipeline = flow(sys.executor)
    .for_each(SpawnTasks{})
    .transform(HeavyCompute{}).block_range<1, 256>()
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>());
```

```bash
python3 scripts/autotune.py --source-dir . --target my_app --run ./my_app
```

See [docs/autotuning.md](docs/autotuning.md) for the full guide.

## Documentation

```bash
pip install mkdocs mkdocs-cinder
mkdocs serve  # http://127.0.0.1:8000
```

The documentation covers:
- Installation and quick start
- Core concepts: flows, task execution, futures, device flows, architecture, memory safety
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
├── debug/                 # Memory-safety demo programs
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

Andes is under active development and not currently accepting external contributions. For questions or bug reports, please open an issue on GitHub.

## License

Andes is released under the BSD 3-Clause License. See [`LICENSE`](LICENSE) for the full text.

## Acknowledgments

Developed at the Salt Systems Lab.

Built on:
- CUDA Dynamic Parallelism (CDP2)
- [Gallatin GPU memory allocator](https://github.com/saltsystemslab/gallatin)
- Cooperative Groups API
