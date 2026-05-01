# Andes AI Developer Guide

Andes is a **GPU task scheduler** for CUDA. It lets you define heterogeneous task graphs that execute on the GPU, with dynamic task spawning, parallel reductions, and composable data-flow pipelines ("flows"). All scheduling, queue management, and memory allocation happen on-device — the host only boots the system and waits for completion.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [Boot Sequence](#boot-sequence)
3. [GpuTaskBase — Writing Raw Tasks](#gputablebase--writing-raw-tasks)
4. [Flows — Composable Pipelines](#flows--composable-pipelines)
5. [Flow Operators Reference](#flow-operators-reference)
6. [Execution and Result Retrieval](#execution-and-result-retrieval)
7. [Memory Model](#memory-model)
8. [Key Constraints and Gotchas](#key-constraints-and-gotchas)

---

## Core Concepts

| Component | Role |
|---|---|
| `GpuTaskBase` | Abstract base for any unit of GPU work |
| `Executor<Task, Context, BlockSize>` | On-device scheduler; owns queues and memory pool |
| `AndesSystem<ExecutorType>` | RAII host wrapper: boots Gallatin + Executor, tears both down |
| `AndesParams` | Configuration struct with sensible defaults |
| `flow(executor)` | Entry point for building declarative pipelines |
| `FinalizedFlow` | A flow compiled and ready for submission |
| `DeviceFuture` / handle | Async result placeholder; polled from host after `launch_tasks()` |
| Gallatin | GPU slab allocator; provides `global_malloc` / `global_free` on device |

---

## Boot Sequence

### Preferred: `AndesSystem` (RAII)

```cpp
#include <andes/andes.cuh>
using namespace andes;

// Choose your executor type (TestContext is the standard context)
using MyExecutor = Executor<GpuTaskBase*, TestContext>;

int main() {
    // Boots Gallatin + Executor with defaults sized for H200-class GPUs.
    AndesSystem<MyExecutor> sys;

    // Access the executor
    MyExecutor* executor = sys.executor;

    // ... build flows, launch tasks ...

    // sys destructor frees executor + Gallatin automatically
}
```

Custom parameters:

```cpp
AndesParams params;
params.gallatin_bytes  = 4ULL << 30;   // 4 GB Gallatin
params.n_queues        = 16;
params.blocks_in_pool  = 8192;
params.slots_per_block = 16384;

AndesSystem<MyExecutor> sys{params};
```

### Legacy: manual init/free

The old API still works and is used throughout the test suite:

```cpp
andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, /*seed=*/42);
auto* executor = MyExecutor::generate_on_device(
    /*n_queues=*/32, /*tasks_per_queue=*/1'000'000'000,
    /*blocks_in_pool=*/16384, /*slots_per_block=*/16384);

// ... use executor ...

MyExecutor::free_on_device(executor);
andes::free_global_allocator();
```

### `AndesParams` defaults

| Field | Default | Meaning |
|---|---|---|
| `gallatin_bytes` | 8 GB | Total device memory for dynamic task allocation |
| `seed` | 42 | Gallatin RNG seed |
| `n_queues` | 32 | Sub-queues per MultiQueue; each doubles threads-per-task |
| `tasks_per_queue` | 1 billion | Per-queue ring-buffer capacity (sequential, not simultaneous) |
| `blocks_in_pool` | 16384 | Concurrent block capacity; pool = blocks × slots × 8 B ≈ 2 GB |
| `slots_per_block` | 16384 | Task pointer slots per pool block |
| `smem_bytes` | 8192 | Shared memory per executor thread block |

---

## GpuTaskBase — Writing Raw Tasks

Use raw tasks when you need direct control over scheduling (e.g., recursive graph traversal). For data-parallel pipelines, prefer flows.

### Subclassing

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

### Allocating and submitting tasks on-device

```cpp
// Inside another __device__ function or task's run():
MyTask* t = (MyTask*) andes::global_malloc(sizeof(MyTask));
new (t) MyTask(output_ptr, 42);
executor->submit(t, round);   // round is the current scheduling round
```

### Recursive tasks

```cpp
__device__ bool run(smem_allocator alloc, uint32_t round,
                    uint64_t tid, uint32_t block_id = 0) override {
    if (depth < max_depth) {
        auto* child = (MyTask*) andes::global_malloc(sizeof(MyTask));
        new (child) MyTask(output, depth + 1, max_depth, executor);
        executor->submit(child, round);
    }
    return true;
}
```

### Key `GpuTaskBase` fields

| Field | Type | Meaning |
|---|---|---|
| `n_threads_in_task` | `uint32_t` | Number of parallel threads for this task |
| `block_size` | `uint32_t` | Threads per block (set via flow's `.block<N>()`) |
| `future_ptr` | `void*` | Linked future for result propagation |
| `run_direct` | function pointer | Devirtualized fast path (set automatically by flows) |

---

## Flows — Composable Pipelines

Flows are the primary API. They compile to chains of `GpuTaskBase` subclasses at compile time and execute through the `Executor`.

### Entry point

```cpp
auto my_flow = flow(executor)
    .transform(AddOne{})
    .filter(IsEven{})
    .transform(MultiplyTwo{});
```

`flow(executor)` captures the executor pointer at compile time. The resulting flow object is host-side only; execution is triggered by `finalize()` + `submit()` + `launch_tasks()`.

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
- `ctx.get_tile_team()` — cooperative-group tile for reductions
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
auto f = flow(executor).transform(AddOne{});
```

- Returns must be wrapped in `wrap(...)` to produce a `CudaTuple`
- **Fusable**: adjacent transforms collapse into one GPU kernel

### `filter(predicate)` — conditional pass-through

```cpp
struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const { return x % 2 == 0; }
};
auto f = flow(executor).transform(AddOne{}).filter(IsEven{});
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
auto f = flow(executor).for_each(SpawnN{}).transform(UseCoord{});
```

- `DIMS<N>(d0, d1, ..., dN)` — N-dimensional spawn grid
- Subsequent stages receive coordinates via `ctx.get_coords()`
- **Not fusable** (creates a task boundary)

### `reduce(reducer)` — parallel reduction

```cpp
// Reducer struct: define accumulate() and get_default()
struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    __device__ static int get_default() { return 0; }
};

auto f = flow(executor)
    .for_each(SpawnN{})
    .transform(GetValue{})
    .reduce(ReducerWrapper<SumReducer>{});
```

- `ReducerWrapper<T>` wraps your reducer struct; include `<andes/operations/reducer_wrapper.cuh>`
- **Not fusable**

### `aggregate(func)` — collect into a `ConcurrentVector`

```cpp
struct CollectInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};
auto f = flow(executor)
    .transform(CollectInts{})
    .aggregate(CollectInts{});   // auto-creates a ConcurrentVector<int>
// Next stage receives ConcurrentVector<int>*
```

- **Not fusable**

### `subflow(sub)` — nested parallel flow

```cpp
auto sub = flow(executor).transform(AddOne{}).transform(MultiplyTwo{});
auto f   = flow(executor).subflow(sub);
// f's next stage receives a DeviceFuture* for the sub result
```

- Launches `sub` as an independent async task
- **Not fusable**

### `while_loop(cond, body)` — conditional iteration

```cpp
auto body = flow(executor).transform(Double{});
auto f    = flow(executor).while_loop(LessThan100{}, body);
```

- Evaluates `cond` before each iteration; loops while `cond` returns `true`
- **Not fusable**

---

## Execution and Result Retrieval

### Without result (`finalize`)

```cpp
auto finalized = my_flow.finalize();
finalized.submit(initial_value);   // device-side: allocates and enqueues root task
executor->launch_tasks();          // host-side: blocking; waits for all tasks
```

### With result (`finalize_with_result`)

```cpp
auto finalized = my_flow.finalize_with_result();
auto handle    = finalized.submit(initial_value);
executor->launch_tasks();

// After launch_tasks returns, the result is ready
auto tuple  = handle.get();               // returns CudaTuple<...>
int  result = tuple.template get<0>();    // extract first element
```

### Async variant

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
executor->launch_tasks_async(stream);    // non-blocking
// ... do other work ...
cudaStreamSynchronize(stream);
```

### Multiple submissions

```cpp
// submit() can be called multiple times before launch_tasks()
auto h1 = finalized.submit(1);
auto h2 = finalized.submit(2);
executor->launch_tasks();    // runs both; handles resolved after return
```

---

## Memory Model

### On-device allocation (task memory)

Tasks are GPU objects allocated from Gallatin. Use `global_malloc` / `global_free` inside device code:

```cpp
// allocate
MyTask* t = (MyTask*) andes::global_malloc(sizeof(MyTask));
new (t) MyTask(...);

// free (usually done inside destroy() or by the executor's cleanup phase)
andes::global_free(t);
```

### Deferred frees

If a task needs to free memory that might still be in use, use the executor's deferred queue:

```cpp
executor->defer_free(ptr);   // freed after the current round completes
```

### Memory ownership

- Flow infrastructure (task queue pool) — managed by `Executor`; freed by `free_on_device`
- Task objects — allocated from Gallatin; freed via `global_free` inside `destroy()` or by the cleanup kernel
- `AndesSystem` — frees executor pool then Gallatin on destruction

---

## Key Constraints and Gotchas

### Task pointer size
`Executor` has `static_assert(sizeof(Task) == 8)` — the task template parameter must be a **pointer** type (8 bytes on 64-bit). Always use `GpuTaskBase*`, never `GpuTaskBase`.

### Functor restrictions
- **No host-side captures** — functors stored in tasks must be GPU-copyable. Use struct fields instead of lambda captures.
- **No virtual calls in functors** — the flow system uses devirtualized function pointers for performance.

### Context template parameter
`Executor` is templated as `Executor<Task, Context, BlockSize=256>`. `TestContext` is the standard context and works for all current use cases. Custom contexts must match the `template<Executor, TaskType, smem_allocator>` signature.

### Fusion rules
Only `transform` and `filter` fuse. Any `for_each`, `reduce`, `aggregate`, `subflow`, or `while_loop` breaks the fusion chain, creating an explicit task boundary.

### Block and tile modifiers
`.block<N>()` and `.tile<N>()` apply to the **preceding** operation. Operations with different block sizes do not fuse:

```cpp
// OK — all default block size, fused into one kernel
flow(executor).transform(A{}).filter(B{}).transform(C{})

// NOT fused — different block sizes
flow(executor).transform(A{}).block<256>()
              .transform(B{}).block<128>()
```

### `launch_tasks()` is blocking
It calls `cudaDeviceSynchronize()` internally. Don't hold device locks or streams across `launch_tasks()`.

### Single executor per Gallatin instance
`AndesSystem` pairs one Gallatin allocator with one Executor. Multiple `AndesSystem` instances simultaneously would require separate GPU contexts or careful sequencing — don't overlap lifetimes.

### `ANDES_STATS` build flag
Compile with `-DANDES_STATS` to enable per-round statistics (task counts, clock cycles, Gallatin segment usage). Call `Executor::print_stats(executor)` or `dump_stats(executor, "file.csv")` after `launch_tasks()`.

### `ANDES_DEBUG` build flag
Compile with `-DANDES_DEBUG` to enable `ANDES_DEBUG_PRINT` macros throughout the flow system.
