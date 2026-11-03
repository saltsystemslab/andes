# API Overview

Andes' API for building device-side task flows on the GPU.

## Core Components

### Flow Builder

The main entry point for building flows:

```cpp
auto my_flow = flow(rt)        // same as flow(rt.executor())
    .transform(...)
    .filter(...)
    .reduce(...);
```

See [Flow Operators](operators.md) for all available operations.

### Runtime and Executor

`andes::runtime` (`<andes/core/runtime.cuh>`, included by `<andes/andes.cuh>`) is the recommended entry point. It builds the executor (task pool + queues) and the Gallatin device allocator from one memory budget:

```cpp
andes::runtime rt;                          // budget auto-sized to the GPU's free memory

// or, configured (one runtime per process):
andes::runtime rt(andes::runtime_config{}
    .memory(16ULL << 30)                    // total budget: executor + allocator
    .max_threads_per_task(1u << 20));
// The destructor frees the executor first, then the allocator.
```

The executor is built first and its footprint measured; the allocator gets the rest of the budget. A budget too small for both throws `std::runtime_error`.

| Member / setting | Meaning |
|---|---|
| `runtime_config::memory(bytes)` | Total device budget for executor + allocator (default: auto-size) |
| `runtime_config::allocator_memory(bytes)` | Size only the allocator pool, exactly; the executor comes on top |
| `.max_threads_per_task()` `.tasks_per_queue()` `.pool_capacity()` / `.pool_blocks()` `.slots_per_block()` `.smem_bytes()` | Executor sizing (unset = builder defaults) |
| `.seed()` `.print_info()` | Allocator seed; print the executor/allocator split |
| `rt.executor()` | The device-resident `Executor*` |
| `rt.launch_tasks()` | Run every submitted flow to completion |
| `rt.make_executor<E>(cfg)` | Extra executor, freed with the runtime (memory outside the budget) |
| `rt.executor_bytes()` / `rt.allocator_bytes()` | Bytes taken by the executor / given to the allocator |
| `andes::basic_runtime<ExecT>` | Same, for another executor type, e.g. `Executor<GpuTaskBase*, 256>` |

See [Quick Start](../getting-started/quickstart.md).

#### Lower-level setup

The pieces `andes::runtime` is built from still work, for tests or for several executors with independent sizing. `scoped_runtime` boots the allocator and owns every executor built inside its scope; `Executor::builder()` builds an executor; `init_global_allocator()` / `free_global_allocator()` manage the allocator by hand. With these, size the allocator so it leaves room for the executors:

```cpp
andes::scoped_runtime rt(8ULL << 30);       // 8 GB Gallatin pool
auto* executor = Executor<>::builder().max_threads_per_task(128).build();
// rt's destructor frees the executor first, then the pool.
```

### CudaTuple

Type-safe tuple for passing data:

```cpp
auto tuple = wrap(1, 2.0f, 3);
int first = tuple.template get<0>();
```

## API Categories

### [Flow Operators](operators.md)

Operations for building flows:
- `transform()` - Apply function to each element
- `filter()` - Keep elements matching condition
- `reduce()` - Combine elements into single value
- `for_each()` - Spawn parallel tasks
- `recurse()` - Self-referential task spawning (divide-and-conquer)
- `aggregate()` - Collect into vector
- `subflow()` / `device_subflow()` - Execute a nested flow
- `while_loop()` - Loop until condition false
- `scan()` / `sort()` / `reduce_by_key()` - Prefix scan, stable sort and keyed reduction over a `for_each` group
- `deterministic_reduce()` / `deterministic_aggregate()` - Bitwise-reproducible reduction and ordered collection
- `aggregate_by_key()` - Group values by key in a hash table
- `close()` - Barrier forwarding one task per group; `carry()` / `readd()` - set values aside and re-attach them
- `load()` - Copy a run-time-selected buffer into device memory
- `wave()` / `frontier()` - Device-side iteration (single- and multi-function waves, frontiers)

See [Flow Operators](operators.md) for the full list and signatures.

### Execution Control

- `finalize()` - Prepare flow for execution
- `finalize_with_result()` - Prepare with result retrieval
- `submit()` - Enqueue task with input
- `rt.launch_tasks()` - Execute queued tasks

### Configuration

- `block<N>()` - Set threads per block on the preceding operation
- Sub-block tiles: call `ctx.template get_tile_team<N>()` inside a functor (no flow modifier)

## Type System

### Automatic Type Deduction

Andes automatically deduces types through the flow chain:

```cpp
auto flow1 = flow(rt)
    .transform(IntToFloat{})   // int -> float
    .transform(FloatToDouble{}) // float -> double
    .transform(DoubleToInt{});  // double -> int
// Result type: int
```

### Type Safety

Compile-time errors for type mismatches:

```cpp
struct TakesInt {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

auto flow1 = flow(rt)
    .transform(ReturnsFloat{})  // Returns float
    .transform(TakesInt{});     // ERROR: expects int
```

## Memory Model

### Device Memory

All flow operations execute on device memory:

```cpp
// Data stays on device throughout flow
auto flow1 = flow(rt)
    .transform(Op1{})  // Device
    .transform(Op2{})  // Device
    .transform(Op3{}); // Device
```

### Host-Device Transfer

Explicit transfer when needed:

```cpp
int* host_result;
cudaMallocHost(&host_result, sizeof(int));

auto flow1 = flow(rt)
    .transform(Process{})
    .transform(CopyToHost{host_result});  // Explicit copy
```

## Error Handling

### Assertions

Use `andes_assert` for runtime checks:

```cpp
struct SafeOp {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        andes_assert(x >= 0, "Value must be non-negative\n");
        return wrap(x);
    }
};
```

### Compile-Time Checks

Static assertions for type safety:

```cpp
static_assert(is_cuda_tuple_v<CudaTuple<int>>, "Must be CudaTuple");
```

## Full API Reference

For complete API documentation including all classes, functions, and implementation details, see the [Doxygen API Reference](../doxygen/html/index.html).

## Next Steps

- Explore [Flow Operators](operators.md) in detail
- See [Examples](../examples/index.md) — runnable programs grouped by operator and pattern
