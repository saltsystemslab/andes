# Andes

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
#include <andes/operations/reducer_wrapper.cuh>

auto skynet = flow(executor)
    .for_each([]__device__(auto& ctx, int) { return DIMS<1>(100'000'000); })
    .transform([]__device__(auto& ctx, int) { return wrap(ctx.get_tid()); })
    .reduce(ReducerWrapper<SumReducer>{});

auto result = skynet.finalize_with_result().submit(0);
executor->launch_tasks();
// Result: 4,999,999,950,000,000 (sum of 0 to 99,999,999)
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

## Getting Started

### Prerequisites

- CUDA 11.8 or later
- CMake 3.18+
- C++17 compatible compiler

### Build

```bash
git clone https://github.com/saltsystemslab/andes.git
cd andes
mkdir build && cd build
cmake ..
make
```

### Run Examples

```bash
cmake .. -DANDES_EXAMPLES=ON
make

./examples/simple_transform_chain
./examples/reduce_sum
./examples/while_loop_basic
```

The `examples/` directory contains 12 working examples covering transforms, filters, reductions, subflows, while loops, aggregation, assertions, and autotuning.

### Run Tests

```bash
cmake .. -DANN_CORRECTNESS=ON
make

./correctness_tests/flow_chain_tests
./correctness_tests/reducer_tests
./correctness_tests/while_loop_tests
./correctness_tests/device_flow_tests
```

### Autotuning

Andes includes an autotuner that searches for optimal block sizes:

```cpp
auto pipeline = flow(executor)
    .for_each(SpawnTasks{})
    .transform(HeavyCompute{}).block_range<1, 256>()
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>()));
```

```bash
python3 scripts/autotune.py \
    --source-dir . --target my_app --run ./my_app
```

See [docs/autotuning.md](docs/autotuning.md) for the full guide.

## Documentation

```bash
pip install mkdocs mkdocs-cinder
mkdocs serve  # http://127.0.0.1:8000
```

The documentation covers:
- Installation and quick start
- Core concepts: flows, task execution, futures, device flows, architecture
- API reference with all operators
- Performance stats and debugging
- Working examples with source

## Project Structure

```
andes/
├── include/andes/          # Header-only library
│   ├── core/              # Flow system, tasks, executors
│   ├── operations/        # Reducers, aggregators
│   └── utils/             # Tuples, allocators, assertions
├── examples/              # 12 compilable examples
├── correctness_tests/     # Test suite
├── scripts/               # Autotuner
├── docs/                  # MkDocs documentation
└── demos/                 # Performance demonstrations
```

## Use Cases

Andes is designed for algorithms with irregular or data-dependent parallelism:

- **Graph traversal** — BFS, DFS, shortest paths
- **Adaptive refinement** — Mesh refinement, sparse operations
- **Recursive algorithms** — Divide-and-conquer, tree construction
- **Iterative solvers** — Convergence loops with dynamic work
- **Multi-stage pipelines** — Producer-consumer chains on device

## Contributing

Andes is under active development and not accepting external contributions at this time. For questions or bug reports, please open an issue on GitHub.

## License

[Add your license here]

## Citation

If you use Andes in your research, please cite:

```
[Add citation information]
```

## Acknowledgments

Developed at the Salt Systems Lab.

Built on:
- CUDA Dynamic Parallelism (CDP2)
- [Gallatin GPU memory allocator](https://github.com/saltsystemslab/gallatin)
- Cooperative Groups API
