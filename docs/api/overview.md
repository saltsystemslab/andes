# API Overview

Andes provides a comprehensive API for building GPU-accelerated flows.

## Core Components

### Flow Builder

The main entry point for building flows:

```cpp
auto my_flow = flow(executor)
    .transform(...)
    .filter(...)
    .reduce(...);
```

See [Flow Operators](operators.md) for all available operations.

### Executor

Manages task queues and GPU execution. The recommended boot pattern is `AndesSystem`, which RAII-pairs the executor with the Gallatin allocator:

```cpp
using TestExecutor = Executor<GpuTaskBase*>;
AndesSystem<TestExecutor> sys;          // 8 GB default Gallatin pool
TestExecutor* executor = sys.executor;
```

Pass an `AndesParams` to override the queue count, pool sizing, or allocator budget. See [Quick Start](../getting-started/quickstart.md).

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
- `aggregate()` - Collect into vector
- `subflow()` - Execute nested flow
- `while_loop()` - Loop until condition false

### Execution Control

- `finalize()` - Prepare flow for execution
- `finalize_with_result()` - Prepare with result retrieval
- `submit()` - Enqueue task with input
- `launch_tasks()` - Execute queued tasks

### Configuration

- `block<N>()` - Set threads per block on the preceding operation
- Sub-block tiles: call `ctx.template get_tile_team<N>()` inside a functor (no flow modifier)

## Type System

### Automatic Type Deduction

Andes automatically deduces types through the flow chain:

```cpp
auto flow1 = flow(executor)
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

auto flow1 = flow(executor)
    .transform(ReturnsFloat{})  // Returns float
    .transform(TakesInt{});     // ERROR: expects int
```

## Memory Model

### Device Memory

All flow operations execute on device memory:

```cpp
// Data stays on device throughout flow
auto flow1 = flow(executor)
    .transform(Op1{})  // Device
    .transform(Op2{})  // Device
    .transform(Op3{}); // Device
```

### Host-Device Transfer

Explicit transfer when needed:

```cpp
int* host_result;
cudaMallocHost(&host_result, sizeof(int));

auto flow1 = flow(executor)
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
