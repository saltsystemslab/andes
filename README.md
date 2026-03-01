# Andes

![Andes Logo](logo.jpg)

**The first library for arbitrary GPU parallelism with dynamic task graphs.**

Andes enables functional programming patterns on GPU with unprecedented flexibility - spawn tasks dynamically, nest flows arbitrarily, and compose complex parallel algorithms without leaving the device.

## Why Andes?

Traditional GPU programming forces you to think in fixed kernel launches. Andes lets you think in **flows** - composable, asynchronous operations that can spawn more work, loop conditionally, and coordinate through futures, all executing entirely on the GPU.

**What makes Andes unique:**
- **Dynamic parallelism** - Tasks spawn tasks, all on device
- **Arbitrary nesting** - Subflows within loops within subflows
- **Automatic fusion** - Multiple operations compiled into single kernels
- **Functional API** - Chain operations with `.transform()`, `.filter()`, `.reduce()`
- **Zero host synchronization** - Entire task graphs execute on GPU
- **Type-safe composition** - Compile-time verification of flow compatibility

## Quick Example

```cpp
#include <andes/core/flow.cuh>
#include <andes/operations/reducer_wrapper.cuh>

// Define operations
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    __device__ static int get_default() { return 0; }
};

// Build flow
auto my_flow = flow(executor)
    .transform(AddOne{})           // x + 1
    .for_each(GenerateRange{})     // Spawn N parallel tasks
    .reduce(ReducerWrapper<SumReducer>{}); // Sum results

// Execute
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(42);
executor->launch_tasks();
auto result = handle.get();
```

## Features

### Core Operations

- **transform** - Map values through functions
- **filter** - Keep values matching predicates  
- **reduce** - Parallel reduction with simplified API
- **aggregate** - Collect values into vectors
- **for_each** - Dynamic parallel task spawning
- **subflow** - Nested asynchronous flows
- **while_loop** - Conditional iteration on device
- **block/tile** - Cooperative thread groups

### Advanced Capabilities

- **Multi-value operations** - Functions with multiple inputs/outputs
- **Automatic unwrapping** - Seamless tuple handling
- **Task fusion** - Multiple operations → single kernel
- **DeviceFutures** - Asynchronous result coordination
- **Memory management** - Integrated Gallatin allocator
- **Type deduction** - Automatic result type inference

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
# Build examples
cmake .. -DANDES_EXAMPLES=ON
make

# Run
./examples/simple_transform_chain
./examples/reduce_sum
./examples/while_loop_basic
```

See `examples/` directory for 8 complete working examples.

### Run Tests

```bash
# Build tests
cmake .. -DANN_CORRECTNESS=ON
make

# Run all tests
./correctness_tests/flow_chain_tests
./correctness_tests/reducer_tests
./correctness_tests/while_loop_tests
```

## Documentation

Comprehensive documentation with tutorials, API reference, and examples:

```bash
# Install dependencies
pip install mkdocs mkdocs-cinder

# Build Doxygen API docs
doxygen Doxyfile

# Build and serve documentation
mkdocs build
mkdocs serve  # View at http://127.0.0.1:8000
```

**Documentation includes:**
- Getting started guide
- Core concepts (flows, tasks, futures)
- Complete API reference
- Working examples with source code
- Advanced patterns (nested loops, subflows)

## Project Structure

```
andes/
├── include/andes/          # Header-only library
│   ├── core/              # Flow system, tasks, executors
│   ├── operations/        # Reducers, aggregators
│   └── utils/             # Tuples, allocators, assertions
├── examples/              # 8 compilable examples
├── correctness_tests/     # Comprehensive test suite
├── docs/                  # MkDocs documentation
└── demos/                 # Performance demonstrations
```

## Simplified Reducer API

Andes provides a streamlined API for common reduction patterns:

```cpp
#include <andes/operations/reducer_wrapper.cuh>

// User defines only the essentials
struct MinReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicMin(acc, value);
    }
    __device__ static int get_default() { return INT_MAX; }
};

// Wrapper handles boilerplate automatically
auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .reduce(ReducerWrapper<MinReducer>{});
```

No need to manually implement `get_result()`, `try_finalize()`, or `default_value()`.

## Performance

Andes achieves high performance through:

- **Task fusion** - Eliminates intermediate memory traffic
- **Device-side scheduling** - Zero host-device synchronization overhead
- **Efficient memory management** - Gallatin allocator for fast device allocation
- **Cooperative groups** - Tile-based parallelism for data sharing

## Use Cases

Andes excels at algorithms requiring:

- **Dynamic work generation** - BFS, DFS, tree traversal
- **Irregular parallelism** - Adaptive mesh refinement, sparse operations
- **Nested parallelism** - Recursive algorithms, divide-and-conquer
- **Complex control flow** - State machines, iterative solvers
- **Pipeline composition** - Multi-stage data processing

## Contributing

Andes is currently under active development and not accepting external contributions at this time.

For questions or bug reports, please open an issue on GitHub.

## License

[Add your license here]

## Citation

If you use Andes in your research, please cite:

```
[Add citation information]
```

## Acknowledgments

Developed at the Salt Systems Lab.

Built on top of:
- CUDA Dynamic Parallelism
- Gallatin GPU memory allocator
- Cooperative Groups API
