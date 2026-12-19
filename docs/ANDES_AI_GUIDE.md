# Andes AI Developer Guide

Andes is a **GPU task scheduler** for CUDA. It lets you define heterogeneous task graphs that execute on the GPU, with dynamic task spawning, parallel reductions, and composable data-flow pipelines ("flows"). All scheduling, queue management, and memory allocation happen on-device — the host only boots the system and waits for completion.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [Boot Sequence](#boot-sequence)
3. [Flows — Composable Pipelines](#flows--composable-pipelines)
4. [Flow Operators](#flow-operators)
5. [Execution and Result Retrieval](#execution-and-result-retrieval)
6. [Memory Model](#memory-model)
7. [Custom Tasks — the escape hatch](#custom-tasks--the-escape-hatch)
8. [Key Constraints and Gotchas](#key-constraints-and-gotchas)

---

## Core Concepts

| Component | Role |
|---|---|
| `GpuTaskBase` | Abstract base for any GPU task; the `Executor`'s default template parameter (`Executor<>` == `Executor<GpuTaskBase*>`). Subclass directly only in the rare cases the flow operators don't cover — see [Custom Tasks](#custom-tasks--the-escape-hatch) |
| `Executor<Task = GpuTaskBase*, executorBlockSize = 256>` | On-device scheduler; owns queues and memory pool. Usually built for you by `andes::runtime` |
| `andes::runtime` | RAII host object (`<andes/core/runtime.cuh>`): builds the executor and the Gallatin allocator from one memory budget, frees both on destruction. `andes::basic_runtime<ExecT>` for another executor type |
| `scoped_runtime` | Lower-level RAII guard: boots Gallatin, owns every executor built within the scope via `Executor::builder()` |
| `flow(rt)` | Entry point for building declarative pipelines (`flow(rt)` == `flow(rt.executor())`) |
| `FinalizedFlow` | A flow compiled and ready for submission |
| `DeviceFuture` / handle | Async result placeholder; read on the host with `handle.get()` after `launch_tasks()` |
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
| `.memory(bytes)` | 0 = auto-size | Total device budget for executor + allocator. Auto-size gives the allocator ~75% of (free memory after the executor - 2 GiB), floored at the Gallatin minimum and capped at 64 GiB. |
| `.allocator_memory(bytes)` | unset | Size only the Gallatin pool, exactly; the executor comes on top. Overrides `.memory()` (last call wins). |
| `.max_threads_per_task(n)` | 2^31 (32 buckets) | Largest task size in threads, a power of 2. Sets the number of queue buckets (`log2(n) + 1`); tasks are bucketed by threads-per-task. |
| `.tasks_per_queue(n)` | 100'000'000 | Ring depth of each size bucket. |
| `.pool_capacity(n)` / `.pool_blocks(n)` | 131'072 blocks | Total task slots (or pool blocks) in the executor's task pool. |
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

A functor is a `__device__`-callable struct or an extended `__device__` lambda. Lambdas may capture by value (`[=] __device__`), which is the usual way to pass device pointers; captured values are copied into the task, so never capture host pointers or references. See [Writing Functors](concepts/writing-functors.md) for the rules and the two places a named struct is required (`make_reducer` callables and `ctx.subtask` children).

```cpp
struct MyFunctor {
    template<typename Context>
    __device__ ReturnType operator()(Context& ctx, ArgType arg) const { ... }
};
```

Commonly used context methods (`TaskPathContext`):
- `ctx.get_task_id()` — logical index of this task within its `for_each` (or recurse) group
- `ctx.get_coords()` — N-dimensional coordinates from a preceding `for_each`
- `ctx.get_block_team()` / `ctx.template get_tile_team<N>()` — cooperative-group teams (`N` a power-of-2 divisor of the block size)
- `ctx.allocate(n)` — per-task shared-memory scratch
- `ctx.subtask(F{}, args...)` — spawn a child inside `recurse`
- `ctx.executor`, `ctx.round` — for building device-side flows

---

## Flow Operators

The operator reference is [api/operators.md](api/operators.md). It covers `transform`, `filter`, `for_each`, `reduce`, `deterministic_reduce`, `aggregate`, `deterministic_aggregate`, `aggregate_by_key`, `scan`, `sort` (and `sort(key_fn)` with `desc` / `by` keys), `top_k`, `sort_comparator`, `reduce_by_key`, `close`, `carry` / `readd`, `subflow`, `while_loop`, `recurse`, `device_subflow`, `load`, `wave`, `frontier`, the monadic `wrap_in` / `unwrap_*` operators and the block-size and tuning modifiers. Iterative device-side patterns are described in [Wave & Frontier](concepts/wave-frontier.md).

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
rt.executor()->launch_tasks_async();   // non-blocking; work runs on the default stream
// ... host work ...
rt.executor()->wait();                 // drain, then finalize handles
```

`launch_tasks()` is exactly `launch_tasks_async(); wait();`. Read handles only after `wait()`.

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
- **Device-copyable state only** — functor state (struct fields or by-value lambda captures) is copied into device tasks. Capture device pointers and values, never host pointers or references.
- **No virtual calls in functors** — the flow system uses devirtualized function pointers for performance.
- **Shared memory** — `ctx.smem_alloc_block()` is block-collective and fails to compile in a block-size-1 task; use `ctx.allocate()` there.
- **`scan` / `sort` / `top_k` / `sort_comparator` / `reduce_by_key`** — block size 1 only. The trailing `.close()` is optional (finalize adds it), and any other operator after one of them, including another of them, splits the group through a buffer automatically (operators.md, Chaining group primitives).

### Fusion rules
`transform`, `filter` (and the monadic `wrap_in` / `unwrap_*` steps, `scan`, `sort`, `reduce_by_key`) fuse with their neighbours. Any `for_each`, `reduce`, `aggregate`, `subflow`, `while_loop`, `recurse`, `wave` or `frontier` creates a task boundary.

To force a boundary after one `transform` / `filter`, append `.no_fuse()`. The marked op then runs as its own task: `flow(rt).for_each(S{}).transform(A{}).no_fuse().transform(B{})` runs `[A] [B]`, not `[A B]`. This is per-task ordering, not a global barrier. If a stage must see every write of the previous one, split it into two flows with `launch_tasks()` between them.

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
Its `wait()` calls `cudaDeviceSynchronize()`. Don't hold device locks or streams across `launch_tasks()`.

### Single `andes::runtime` per process
Gallatin is a global singleton, so only one `andes::runtime` (or `scoped_runtime`) can be live at a time. For more executors use `rt.make_executor<E>(cfg)` — they're all registered and freed together — but don't overlap runtime lifetimes.

### `ANDES_STATS` build flag
Configure with `-DANDES_STATS=ON`. Every `launch_tasks()` then prints the per-round report and a flow-profile block and resets the counters (`ANDES_STATS_QUIET=1` silences the per-launch output). See [Performance Stats](concepts/stats.md).

### `ANDES_DEBUG` build flag
Configure with `-DANDES_DEBUG=ON`. It compiles in `andes_assert(...)` checks (which trap on failure) and other debug-only validation; in Release builds they compile to nothing. See [Build & environment reference](reference/configuration.md).
