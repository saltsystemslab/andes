# Flow System

The Andes flow system enables functional programming patterns on the GPU with automatic task fusion and asynchronous execution.

## Core Concepts

### Flows

A **flow** is a chain of operations that process data on the GPU. Flows are built using a fluent API:

```cpp
auto my_flow = flow(rt)
    .transform(AddOne{})
    .filter(IsEven{})
    .transform(MultiplyTwo{});
```

Flows are:

- **Immutable**: Each operation returns a new flow
- **Type-safe**: Compile-time type checking
- **Zero-overhead**: All building happens at compile time

### Operations

Operations are functors that process data. They must:

- Accept a `Context&` as the first parameter
- Be marked `__device__`
- Be `const` (struct form only; lambdas don't need this)
- For `transform`, return either a bare value (single output) or a `CudaTuple` built with `wrap()` (zero or several outputs); other operators have their own return types (see the [operator reference](../api/operators.md))

Both struct functors and `__device__` lambdas work. Pick whichever reads
better — see the [Writing Functors](writing-functors.md) guide for the
detailed comparison and the constraints that apply to each.

=== "Struct"

    ```cpp
    // Single return value — bare type is fine
    struct MyOperation {
        template<typename Context>
        __device__ int operator()(Context& ctx, int x) const {
            return x * 2;
        }
    };

    // Multiple return values — use CudaTuple via wrap()
    struct MultiArgOperation {
        template<typename Context>
        __device__ CudaTuple<int,int> operator()(Context& ctx, int x, int y, int z) const {
            return wrap(x, y+z);
        }
    };
    ```

=== "Lambda"

    ```cpp
    // Single return value — auto-wraps to CudaTuple<int>
    auto my_op = [] __device__ (auto& ctx, int x) { return x * 2; };

    // Multiple return values — wrap() explicit
    auto multi_arg_op = [] __device__ (auto& ctx, int x, int y, int z) {
        return wrap(x, y + z);
    };
    ```

If the call shape doesn't match what the operator expects, Andes emits a
single human-readable error block instead of an opaque template
traceback. Details and the implementation are documented in
[Writing Functors → Compile-time diagnostics](writing-functors.md#compile-time-diagnostics).

### Task Fusion

Adjacent fusable operations are automatically combined into single GPU kernels. Tasks fuse until they reach a non-fusable task, which creates a boundary:

**Fusable operations:**

- `transform()`
- `filter()`

**Non-fusable operations** (create task boundaries):

- `reduce()`
- `for_each()`
- `aggregate()`
- `subflow()`
- `device_subflow()`
- `while_loop()`

Example:
```cpp
auto flow1 = flow(rt)
    .transform(Op1{})   // \
    .transform(Op2{})   //  } Fused group 1
    .filter(Op3{})      // /
    .reduce(Reducer{})  // closes group 1 (fast hand-off, no queue hop)
    .transform(Op4{});  // Fused group 2
```

This creates 2 GPU tasks: group 1 (the fused transforms/filters, reduced at the end) and group 2 (`Op4`). `reduce` is a boundary — nothing downstream fuses into it — but the transform→reduce hand-off has no intermediate queue hop.

### Execution Model

Flows execute asynchronously:

1. **Build**: Create flow chain (compile-time)
2. **Finalize**: Prepare for execution
3. **Submit**: Enqueue task with input data
4. **Execute**: Launch GPU kernels
5. **Retrieve**: Get results via futures

```cpp
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(input);
rt.launch_tasks();    // blocks until the GPU drains
auto result = handle.get();  // safe immediately after launch_tasks()
```

`launch_tasks()` is host-blocking: it is `launch_tasks_async()` followed by `wait()`, which calls `cudaDeviceSynchronize()`. By the time it returns every future is ready, so `handle.get()` returns immediately. (`get()` only throws if you call it *before* `launch_tasks()`.)

### Context

Each operation receives a `Context` object providing access to execution state:

**Thread identification:**
- `get_task_id()` - Logical task index within the enclosing `for_each` (or recurse) group
- `get_coords()` - Multi-dimensional coordinates (for 2D/3D for_each)
- `get_max_coords()` - Maximum dimensions

**Parallelism control:**
- `get_block_rank()` - Rank within the block (0 to block_size-1)
- `get_block_team()` - Cooperative group team of all threads in the block
- `template get_tile_team<N>()` - Sub-block tile of `N` threads partitioned off the block team (`N` must be a power-of-2 divisor of `block_size`); call `.thread_rank()` on the returned tile for rank-within-tile

```cpp
struct UseContext {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        int tid = (int)ctx.get_task_id();
        auto coords = ctx.get_coords();
        return wrap(x + tid);
    }
};
```

## Data Flow

### CudaTuple

All data flows through `CudaTuple`, which:

- Stores multiple values
- Automatically unwraps for operation inputs
- Is created with `wrap()` for multi-value outputs (a `transform` may also return a bare value, which is wrapped automatically)

```cpp
// Single value
auto single = wrap(42);  // CudaTuple<int>

// Multiple values
auto multi = wrap(1, 2.0f, 3);  // CudaTuple<int, float, int>

// Accessing values
int first = multi.template get<0>();   // 1
float second = multi.template get<1>(); // 2.0f
```

### Automatic Unwrapping

Operations receive unwrapped arguments:

```cpp
struct AddPair {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        // Receives two ints, not CudaTuple<int, int>
        return wrap(a + b);
    }
};

auto result = flow(rt)
    .transform(MakePair{})  // Returns CudaTuple<int, int>
    .transform(AddPair{});  // Receives int, int (unwrapped)
```

## Next Steps

- Learn about [Task Execution](task-execution.md)
- Understand [Futures](futures.md)
- See [Flow Operators](../api/operators.md)
