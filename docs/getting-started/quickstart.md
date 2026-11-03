# Quick Start

This guide walks you through building and running your first Andes flow. You will define two operations, chain them with the fluent flow builder, and launch the GPU — all from about thirty lines of code.

## Step 1: Include the Headers

```cpp
#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;
```

`<andes/andes.cuh>` is the umbrella header: it brings in the flow builder, the executor, and `andes::runtime` (`<andes/core/runtime.cuh>`), the one object that sets up all of Andes' device memory.

## Step 2: Define Operations

Operations are device-callable functors. Each takes a `Context&` as its first parameter; the rest are the values flowing through the pipeline. Single-value returns can be bare types, but using `wrap(...)` keeps the multi-value form available later:

```cpp
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};
```

Functor state (struct fields, or by-value lambda captures) is copied to the device with the task, so it may hold values and device pointers but not host pointers or references. Use struct fields or `[=] __device__` captures for parameters.

You can also write each operation as a `__device__` lambda for less
boilerplate:

```cpp
auto add_one      = [] __device__ (auto& ctx, int x) { return wrap(x + 1); };
auto multiply_two = [] __device__ (auto& ctx, int x) { return wrap(x * 2); };
```

The lambda and struct forms compose freely — every operator accepts
both. See [Writing Functors](../concepts/writing-functors.md) for the
detailed comparison, capture rules, and the two spots where a struct is
still required (`make_reducer` and `ctx.subtask`).

## Step 3: Boot the Runtime

`andes::runtime` builds the executor (task pool + queues) and the Gallatin device allocator from one memory budget. Construct one near the top of `main`; its destructor tears everything down in reverse order:

```cpp
int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640));
```

A bare `andes::runtime rt;` uses the executor defaults and auto-sizes the budget to the GPU's free memory. To cap Andes' total footprint, pass `.memory(bytes)`: the executor is built first, its exact size is measured, and the allocator gets the rest, so the executor can never be starved by the allocator. A budget too small for both throws `std::runtime_error` with a message saying what to raise. Tune `max_threads_per_task`, `tasks_per_queue`, and `pool_capacity` when you scale up.

## Step 4: Build the Flow

Chain operations with the fluent builder. Adjacent `transform`/`filter` calls fuse into a single kernel automatically:

```cpp
    auto my_flow = flow(rt)
        .transform(AddOne{})
        .transform(MultiplyTwo{});
```

Nothing has been launched yet — flow construction is entirely a compile-time exercise.

## Step 5: Finalize

`finalize_with_result()` prepares the flow for submission and gives you a handle for the eventual output. Use `finalize()` instead when you only care about side effects.

```cpp
    auto finalized = my_flow.finalize_with_result();
```

## Step 6: Submit Input

`submit()` enqueues a single task with the given input value. Returns a result handle:

```cpp
    auto handle = finalized.submit(42);
```

## Step 7: Launch the GPU

`launch_tasks()` starts the on-device controller, runs every round until the queues drain, and blocks until the GPU is idle:

```cpp
    rt.launch_tasks();
```

You do **not** need to call `cudaDeviceSynchronize()` afterwards — `launch_tasks()` calls it internally before returning.

## Step 8: Read the Result

After `launch_tasks()` returns, every future is ready:

```cpp
    int result = handle.get();   // (42 + 1) * 2 = 86

    printf("Result: %d\n", result);
    return 0;
}
```

That's the whole program. `rt`'s destructor frees the executor first, then the Gallatin pool — no manual cleanup.

## Complete Example

This is the `examples/simple_transform_chain.cu` program end-to-end:

```cpp
#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

int main() {
    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640));

    auto my_flow = flow(rt)
        .transform(AddOne{})
        .transform(MultiplyTwo{});

    auto finalized = my_flow.finalize_with_result();
    auto handle    = finalized.submit(42);
    rt.launch_tasks();

    int result = handle.get();

    printf("Result: %d (expected 86)\n", result);

    return (result == 86) ? 0 : 1;
}
```

Build and run it:

```bash
cmake --build build --target simple_transform_chain
./build/examples/simple_transform_chain
# Result: 86 (expected 86)
```

## Key Concepts

### Operations return `CudaTuple` via `wrap()`

```cpp
return wrap(x * 2);        // single value
return wrap(x, y, z);      // three-tuple
```

### Operations receive unwrapped arguments

A pipeline stage that produces `CudaTuple<int, int>` feeds the next stage as two separate `int` parameters:

```cpp
struct AddPair {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        return wrap(a + b);
    }
};
```

### Automatic fusion

Adjacent `transform()` and `filter()` operations fuse into a single GPU kernel — one launch, no intermediate memory traffic:

```cpp
auto fused = flow(rt)
    .transform(AddOne{})        // ┐
    .filter(IsEven{})           // ├─ fused into one kernel
    .transform(MultiplyTwo{});  // ┘
```

`reduce`, `for_each`, `aggregate`, `subflow`, and `while_loop` are fusion boundaries.

## Next Steps

- [Flow System concepts](../concepts/flow-system.md) — the mental model behind the builder
- [Architecture](../concepts/architecture.md) — how rounds, queues, and CDP2 tail-launches fit together
- [Flow Operators](../api/operators.md) — the full operator reference
- [Examples](../examples/index.md) — runnable programs covering every operator
