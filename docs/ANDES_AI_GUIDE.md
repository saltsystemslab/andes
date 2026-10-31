# Andes AI Developer Guide

Andes is a **GPU task scheduler** for CUDA. It lets you define heterogeneous task graphs that execute on the GPU, with dynamic task spawning, parallel reductions, and composable data-flow pipelines ("flows"). All scheduling, queue management, and memory allocation happen on-device — the host only boots the system and waits for completion.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [Boot Sequence](#boot-sequence)
3. [Flows — Composable Pipelines](#flows--composable-pipelines)
4. [Flow Operators Reference](#flow-operators-reference)
5. [Execution and Result Retrieval](#execution-and-result-retrieval)
6. [Memory Model](#memory-model)
7. [Custom Tasks — the escape hatch](#custom-tasks--the-escape-hatch)
8. [Key Constraints and Gotchas](#key-constraints-and-gotchas)

---

## Core Concepts

| Component | Role |
|---|---|
| `GpuTaskBase` | Abstract base for any GPU task; the `Executor`'s default template parameter (`Executor<>` == `Executor<GpuTaskBase*>`). Subclass directly only in the rare cases the flow operators don't cover — see [Custom Tasks](#custom-tasks--the-escape-hatch) |
| `Executor<Task = GpuTaskBase*, BlockSize = 256>` | On-device scheduler; owns queues and memory pool. Usually built for you by `andes::runtime` |
| `andes::runtime` | RAII host object (`<andes/core/runtime.cuh>`): builds the executor and the Gallatin allocator from one memory budget, frees both on destruction. `andes::basic_runtime<ExecT>` for another executor type |
| `scoped_runtime` | Lower-level RAII guard: boots Gallatin, owns every executor built within the scope via `Executor::builder()` |
| `flow(rt)` | Entry point for building declarative pipelines (`flow(rt)` == `flow(rt.executor())`) |
| `FinalizedFlow` | A flow compiled and ready for submission |
| `DeviceFuture` / handle | Async result placeholder; polled from host after `launch_tasks()` |
| Gallatin | GPU slab allocator; provides `global_malloc` / `global_free` on device |

---

## Boot Sequence

### Preferred: `andes::runtime`

```cpp
#include <andes/andes.cuh>          // includes <andes/core/runtime.cuh>
using namespace andes;

int main() {
    andes::runtime rt;              // executor + Gallatin allocator, budget auto-sized to the GPU

    // or, with an explicit budget and executor sizing:
    // andes::runtime rt(andes::runtime_config{}
    //     .memory(16ULL << 30)                  // total: executor + allocator
    //     .max_threads_per_task(1u << 20));

    auto f = flow(rt).transform(AddOne{}).finalize_with_result();
    auto h = f.submit(41);
    rt.launch_tasks();

    // rt's destructor frees the executor first, then the Gallatin pool.
}
```

The executor is built first and its exact footprint measured; the allocator gets the rest of the budget. So the executor can't be starved by the allocator and there is no init order to get wrong. A budget too small for the executor plus the allocator's minimum pool throws `std::runtime_error` with a message saying what to raise. `rt.executor()` returns the device-resident `Executor*` wherever a pointer is needed. `rt.make_executor<E>(cfg)` builds an extra executor (memory taken outside the budget) that the runtime frees, LIFO, before the allocator. `rt.executor_bytes()` / `rt.allocator_bytes()` report the split.

### `runtime_config` settings

| Setting | Default | Meaning |
|---|---|---|
| `.memory(bytes)` | 0 = auto-size | Total device budget for executor + allocator. Auto-size gives the allocator ~75% of the free memory left after the executor (min 8 GiB, max 64 GiB). |
| `.allocator_memory(bytes)` | unset | Size only the Gallatin pool, exactly; the executor comes on top. Overrides `.memory()` (last call wins). |
| `.max_threads_per_task(n)` | 1024 | Caps the MultiQueue sub-queue range (covers threads-per-task up to `n`). |
| `.tasks_per_queue(n)` | 1'000'000'000 | Per-queue ring-buffer capacity. |
| `.pool_capacity(n)` / `.pool_blocks(n)` | derived from defaults | Total task slots across the memory pool. |
| `.slots_per_block(n)` | 1024 | Slots per pool block. |
| `.smem_bytes(n)` | `EXECUTOR_SMEM_SIZE_DEFAULT` | Per-block shared-memory budget. |
| `.seed(s)` / `.print_info()` | 42 / off | Allocator seed; print the executor/allocator split at startup. |

The executor settings map one-to-one onto the `Executor::builder()` methods of the same name; unset fields keep the builder defaults.

### Lower-level: `scoped_runtime` + `Executor::builder()`

The pieces `andes::runtime` is built from still work, e.g. for tests or several executors with independent sizing. Here you size the Gallatin pool yourself and must leave room for the executors:

```cpp
andes::scoped_runtime rt(8ULL << 30);          // boots Gallatin (8 GB pool)
auto* executor = Executor<>::builder()
    .max_threads_per_task(1024)
    .build();                                  // auto-registered with rt
```

Every executor created via `builder()` inside the scope is freed in reverse-construction order before the allocator. Without any scope, `init_global_allocator(bytes, seed)` / `free_global_allocator()` and `Executor::free_on_device(...)` are the manual equivalents.

---

## Flows — Composable Pipelines

Flows are the primary (and intended) API. The chain is built host-side at compile time, lowered to typed GPU tasks during `finalize()`, and dispatched by the `Executor` on `launch_tasks()`. Every supported pattern — per-element transforms, conditional filters, dynamic spawning, reductions, aggregation, nested subflows, conditional iteration, on-device flow construction, wavefronts, frontiers, recursion — is expressed through the flow operators below. For the rare case where none of those fit, see [Custom Tasks](#custom-tasks--the-escape-hatch).

### Entry point

```cpp
auto my_flow = flow(rt)
    .transform(AddOne{})
    .filter(IsEven{})
    .transform(MultiplyTwo{});
```

`flow(rt)` (or `flow(executor_ptr)`) captures the executor pointer at compile time. The resulting flow object is host-side only; execution is triggered by `finalize()` + `submit()` + `launch_tasks()`.

### Functor signature

All flow functors must be:
- **Structs** (no lambda captures — GPU can't capture host-side state)
- **`__device__`** callable
- **Stateless** (all data passed via arguments or captured in struct fields that are device-copyable)

Standard signature:

```cpp
struct MyFunctor {
    template<typename Context>
    __device__ ReturnType operator()(Context& ctx, ArgType arg) const { ... }
};
```

`Context` provides:
- `ctx.get_coords()` — coordinates from a preceding `for_each`
- `ctx.get_block_team()` — cooperative-group team of all threads in the block
- `ctx.template get_tile_team<N>()` — sub-block tile of `N` threads (must be a power-of-2 divisor of `block_size`)
- `ctx.submit(task)` — submit a new task to the executor

---

## Flow Operators Reference

### `transform(func)` — element-wise mapping

```cpp
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};
auto f = flow(rt).transform(AddOne{});
```

- Returns must be wrapped in `wrap(...)` to produce a `CudaTuple`
- **Fusable**: adjacent transforms collapse into one GPU kernel

### `filter(predicate)` — conditional pass-through

```cpp
struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const { return x % 2 == 0; }
};
auto f = flow(rt).transform(AddOne{}).filter(IsEven{});
```

- Returns `bool`; `false` terminates the flow for that value
- **Fusable** with adjacent transforms

### `for_each(func)` — spawn a grid of parallel tasks

```cpp
struct SpawnN {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, uint64_t n) const {
        return DIMS<1>(n);   // spawn n tasks in 1D
    }
};
struct UseCoord {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t /*unused*/) const {
        auto coords = ctx.get_coords();
        return wrap(coords[0]);
    }
};
auto f = flow(rt).for_each(SpawnN{}).transform(UseCoord{});
```

- `DIMS<N>(d0, d1, ..., dN)` — N-dimensional spawn grid
- Subsequent stages receive coordinates via `ctx.get_coords()`
- **Not fusable** (creates a task boundary)

### `reduce(reducer)` — parallel reduction

```cpp
// Reducer struct: define identity(), combine(), commit()
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

auto f = flow(rt)
    .for_each(SpawnN{})
    .transform(GetValue{})
    .reduce(SumReducer{});   // auto-wrapped in ReducerWrapper<>
```

- For sums / min / max / bitwise, use the canned `sum_reducer<T>()`, `max_reducer<T>()`, etc. from `<andes/operations/lambda_reducer.cuh>`
- **Not fusable**

### `aggregate(func)` — collect into a `ConcurrentVector`

```cpp
struct CollectInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};
auto f = flow(rt)
    .transform(CollectInts{})
    .aggregate(CollectInts{});   // auto-creates a ConcurrentVector<int>
// Next stage receives ConcurrentVector<int>*
```

- **Not fusable**

### `subflow(sub)` — nested parallel flow

```cpp
auto sub = flow(rt).transform(AddOne{}).transform(MultiplyTwo{});
auto f   = flow(rt).subflow(sub);
// f's next stage receives a DeviceFuture* for the sub result
```

- Launches `sub` as an independent async task
- **Not fusable**

### `while_loop(cond, body)` — conditional iteration

```cpp
auto body = flow(rt).transform(Double{});
auto f    = flow(rt).while_loop(LessThan100{}, body);
```

- Evaluates `cond` before each iteration; loops while `cond` returns `true`
- **Not fusable**

---

## Execution and Result Retrieval

### Without result (`finalize`)

```cpp
auto finalized = my_flow.finalize();
finalized.submit(initial_value);   // device-side: allocates and enqueues root task
rt.launch_tasks();                 // host-side: blocking; waits for all tasks
```

### With result (`finalize_with_result`)

```cpp
auto finalized = my_flow.finalize_with_result();
auto handle    = finalized.submit(initial_value);
rt.launch_tasks();

// After launch_tasks returns, the handle is finalized.
// get() returns the result type directly:
//   * 1 result type  -> T          (no wrapper)
//   * N result types -> std::tuple<T1, T2, ...>  (supports structured bindings)
//   * 0 result types -> void
int result = handle.get();

// Multi-result example:
//   auto [a, b] = handle.get();
```

### Skipped vs ready

A handle is in one of these terminal states after `launch_tasks()`:

* `handle.is_ready()` true, `handle.was_skipped()` false — a real result was
  computed and `handle.get()` returns it.
* `handle.is_ready()` false, `handle.was_skipped()` true — the chain owing
  this future was skipped: an upstream filter dropped every task, or no
  terminal task ran. `handle.get()` returns a zero-init / default value.

If neither flag is set, you called `get()` before `launch_tasks()` — `get()`
throws in that case. Check `was_skipped()` first when correctness depends on
distinguishing a real zero from "the chain produced no result".

### Async variant

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
rt.executor()->launch_tasks_async(stream);    // non-blocking
// ... do other work ...
cudaStreamSynchronize(stream);
```

### Multiple submissions

```cpp
// submit() can be called multiple times before launch_tasks()
auto h1 = finalized.submit(1);
auto h2 = finalized.submit(2);
rt.launch_tasks();           // runs both; handles resolved after return
```

---

## Memory Model

### On-device allocation

Gallatin's `global_malloc` / `global_free` are available from device code. Two common cases:

**Auxiliary buffers** produced by a flow functor and consumed downstream:

```cpp
struct ProduceBuffer {
    template<typename Ctx>
    __device__ CudaTuple<int*> operator()(Ctx& ctx, uint64_t n) const {
        int* buf = (int*) andes::global_malloc(sizeof(int) * n);
        // ... initialize buf ...
        return wrap(buf);   // downstream stage receives int*
    }
};
```

Free the buffer in a later stage, or hand it to `.aggregate(...)`'s `ConcurrentVector` machinery — that path handles the lifecycle for you.

**Custom task instances** (see [Custom Tasks](#custom-tasks--the-escape-hatch)) are allocated the same way:

```cpp
MyTask* t = (MyTask*) andes::global_malloc(sizeof(MyTask));
new (t) MyTask(...);
executor->submit(t, round);
```

### Deferred frees

If a buffer or task might still be live when a `global_free` would run (e.g., it was handed to multiple downstream consumers, or a child task may still need its parent's state), use the executor's deferred queue:

```cpp
executor->defer_free(ptr);   // freed after the current round completes
```

### Memory ownership

- Flow infrastructure (task queue pool) — managed by `Executor`; freed by `free_on_device`
- Flow-generated task objects — allocated from Gallatin by the framework; freed by the executor's cleanup kernel between rounds
- Custom tasks (`GpuTaskBase` subclasses) — `global_malloc`'d by you; freed via `global_free` in `destroy()` or by the cleanup kernel
- User-allocated buffers (from `global_malloc` inside a functor) — your responsibility; free explicitly or `defer_free`
- `andes::runtime` (and the lower-level `scoped_runtime`) — frees every registered executor (LIFO) then Gallatin on destruction

---

## Custom Tasks — the escape hatch

The flow operators cover every pattern Andes is designed for, so most user code never reaches this section. But the executor is generic — it schedules any class derived from `GpuTaskBase`, not only the typed task chains that `flow(...)` produces. If you have a pattern that doesn't fit a flow operator (custom scheduling glue, interop with another framework, ad-hoc graph construction), subclass `GpuTaskBase` directly and submit instances to the executor.

For divide-and-conquer that *does* fit, prefer `.recurse(...)` — it inherits reducer/future plumbing for free, where a custom task has to wire that up itself.

### The interface

```cpp
struct MyTask : andes::GpuTaskBase {
    int* output;
    int  value;

    // n = number of threads assigned to this task (1 for serial tasks)
    __host__ __device__ MyTask(int* out, int v, uint32_t n = 1)
        : GpuTaskBase(n), output(out), value(v) {}

    // Called on-device. Return true when the task is done.
    __device__ bool run(smem_allocator alloc, uint32_t round,
                        uint64_t tid, uint32_t block_id = 0) override {
        atomicAdd(output, value);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};
```

`n_threads_in_task` (set via the `GpuTaskBase` constructor) controls how many threads the executor launches into `run()`. Use 1 for serial tasks; the executor batches many of them into one kernel.

### Allocating and submitting on-device

```cpp
// Inside another __device__ function or a task's run():
MyTask* t = (MyTask*) andes::global_malloc(sizeof(MyTask));
new (t) MyTask(output_ptr, 42);
executor->submit(t, round);   // round is the current scheduling round
```

### Recursive submission

Custom tasks can spawn children from inside `run()`:

```cpp
__device__ bool run(smem_allocator alloc, uint32_t round,
                    uint64_t tid, uint32_t block_id = 0) override {
    if (depth < max_depth) {
        auto* child = (MyTask*) andes::global_malloc(sizeof(MyTask));
        new (child) MyTask(output, depth + 1, max_depth);
        executor->submit(child, round);
    }
    return true;
}
```

For most divide-and-conquer patterns, `.recurse(...)` is the better choice — it threads the reducer and future plumbing through children automatically.

### Key `GpuTaskBase` fields

| Field | Type | Meaning |
|---|---|---|
| `n_threads_in_task` | `uint32_t` | Number of parallel threads for this task |
| `block_size` | `uint32_t` | Threads per block (set via flow's `.block<N>()`) |
| `future_ptr` | `void*` | Linked future for result propagation |
| `run_direct` | function pointer | Devirtualized fast path (set automatically by flows) |

---

## Key Constraints and Gotchas

### Task pointer size
`Executor` has `static_assert(sizeof(Task) == 8)` — the task template parameter must be a **pointer** type (8 bytes on 64-bit). Always use `GpuTaskBase*`, never `GpuTaskBase`.

### Functor restrictions
- **No host-side captures** — functors stored in tasks must be GPU-copyable. Use struct fields instead of lambda captures.
- **No virtual calls in functors** — the flow system uses devirtualized function pointers for performance.

### Fusion rules
Only `transform` and `filter` fuse. Any `for_each`, `reduce`, `aggregate`, `subflow`, or `while_loop` breaks the fusion chain, creating an explicit task boundary.

### Block size modifier
`.block<N>()` applies to the **preceding** operation. Operations with different block sizes do not fuse:

```cpp
// OK — all default block size, fused into one kernel
flow(rt).transform(A{}).filter(B{}).transform(C{})

// NOT fused — different block sizes
flow(rt).transform(A{}).block<256>()
              .transform(B{}).block<128>()
```

### `launch_tasks()` is blocking
It calls `cudaDeviceSynchronize()` internally. Don't hold device locks or streams across `launch_tasks()`.

### Single `andes::runtime` per process
Gallatin is a global singleton, so only one `andes::runtime` (or `scoped_runtime`) can be live at a time. For more executors use `rt.make_executor<E>(cfg)` — they're all registered and freed together — but don't overlap runtime lifetimes.

### `ANDES_STATS` build flag
Compile with `-DANDES_STATS` to enable per-round statistics (task counts, clock cycles, Gallatin segment usage). Call `Executor::print_stats(rt.executor())` or `dump_stats(rt.executor(), "file.csv")` after `launch_tasks()`.

### `ANDES_DEBUG` build flag
Compile with `-DANDES_DEBUG` to enable `ANDES_DEBUG_PRINT` macros throughout the flow system.
