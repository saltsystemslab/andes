# Quick Start

This guide walks you through building and running your first Andes flow. You will define two operations, chain them with the fluent flow builder, and launch the GPU — all from about thirty lines of code.

## Step 1: Include the Headers

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = Executor<>;
```

`<andes/utils/scoped_runtime.cuh>` brings in `scoped_runtime`, the RAII guard that boots the Gallatin allocator. `Executor<>` uses the default template parameter `GpuTaskBase*` — the only specialization the framework actually supports.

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

Functors must be **stateless** — no host-side captures. Use struct fields if you need parameters.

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

`scoped_runtime` is one RAII guard for the whole runtime — Gallatin pool and every executor built inside the scope. Construct one near the top of `main` and the destructor handles cleanup in reverse order:

```cpp
int main() {
    andes::scoped_runtime rt(8ULL << 30);   // 8 GB Gallatin pool

    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640)
        .build();                            // auto-registered with rt
```

The builder defaults are sane for examples; tune `max_threads_per_task`, `tasks_per_queue`, and `pool_capacity` when you scale up. Build as many executors as you like — every executor created within the scope is freed at scope exit, before the Gallatin pool is released.

## Step 4: Build the Flow

Chain operations with the fluent builder. Adjacent `transform`/`filter` calls fuse into a single kernel automatically:

```cpp
    auto my_flow = flow(executor)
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
    executor->launch_tasks();
```

You do **not** need to call `cudaDeviceSynchronize()` afterwards — `launch_tasks()` calls it internally before returning.

## Step 8: Read the Result

After `launch_tasks()` returns, every future is ready:

```cpp
    auto result_tuple = handle.get();
    int result = result_tuple.template get<0>();   // (42 + 1) * 2 = 86

    printf("Result: %d\n", result);
    return 0;
}
```

That's the whole program. `rt`'s destructor frees the executor first, then the Gallatin pool — no manual cleanup.

## Shortcut: `.run()`

Steps 6–8 (submit → launch → get) are the common case, so a finalized flow has a
one-call shortcut that does all three:

```cpp
    int result = my_flow.finalize_with_result().run(42);   // = submit + launch + get
```

`.run(args...)` submits the input, calls `launch_tasks()`, and returns the
result. Fire-and-forget flows have it too: `flow(exec)....finalize().run(args...)`
submits and launches. Reach for the explicit `submit()` / `launch_tasks()` /
`get()` form only when you want to batch several flows into one `launch_tasks()`
drain, or need the handle for `try_get()` / `was_skipped()`.

## Moving data in and out

The example above threads a single scalar through the flow. For real arrays, use
`andes::device_buffer<T>` instead of hand-rolling `cudaMalloc` / `cudaMemcpy` /
`cudaFree`:

```cpp
#include <andes/utils/device_buffer.cuh>   // (also in <andes/andes.cuh>)

std::vector<int> host = {1, 2, 3, 4};
andes::device_buffer<int> d = andes::to_device(host);   // upload
// ... pass d.data() / d.size() into a flow, then .run() it ...
std::vector<int> back = d.to_host();                    // download
// d frees itself at scope exit.
```

See [`examples/data_plane_run.cu`](../examples/index.md) for a full
upload → `.run()` → download cycle.

## Complete Example

This is `examples/simple_transform_chain.cu` end-to-end:

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = Executor<>;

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
    andes::scoped_runtime rt(8ULL << 30);

    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640)
        .build();

    auto my_flow = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{});

    auto finalized = my_flow.finalize_with_result();
    auto handle    = finalized.submit(42);
    executor->launch_tasks();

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
auto fused = flow(executor)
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
