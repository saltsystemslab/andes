# Architecture

This page describes how Andes executes work on the GPU. Understanding the executor's round-based model helps when reasoning about performance, debugging task ordering, or interpreting stats output.

## The Executor

The executor is the runtime engine. It manages task queues, launches kernels, and schedules work in rounds until all tasks drain. From the host, a single call drives the entire execution:

```cpp
rt.launch_tasks();   // host-blocking; returns when the GPU is idle
                     // (same as rt.executor()->launch_tasks())
```

Internally, `launch_tasks()` launches the controller kernel (`executor_main_kernel`) once from the host. The controller is not persistent: each round it dispatches that round's work and then tail-launches the next controller instance on the device (see [CDP2 Tail-Launch](#cdp2-tail-launch)). When no work remains, no further controller is launched, the grid tree completes, and the `cudaDeviceSynchronize()` in `wait()` returns. There are no host round-trips during execution.

## Round-Based Execution

Execution proceeds in discrete rounds. Each round:

1. **Dispatch** — The controller reads tasks from the active queues and launches a kernel per queue to process them.
2. **Produce** — Running tasks may create new tasks (via `for_each`, `subflow`, `device_subflow`, etc.). New tasks are enqueued into the *next* round's queues.
3. **Drain deferred** — The holder queue is checked. Tasks whose futures have become ready are moved into the active queues.
4. **Clean up** — Completed tasks are freed back to the memory pool. Queues rotate.
5. **Repeat** — If any queue has work, the controller launches the next round via CDP2 tail-launch.

```
Round 0          Round 1          Round 2
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Process   │────→│ Process   │────→│ Process   │
│ tasks     │     │ new tasks │     │ deferred  │
│           │     │ + deferred│     │ tasks     │
└──────────┘     └──────────┘     └──────────┘
     │                │
     └─ new tasks ──→ │
                      └─ deferred tasks ready ──→
```

Rounds continue until all queues are empty and no deferred tasks remain.

## Queue Structure

The executor uses three rotating `MultiQueue` instances plus two special-purpose queues:

### MultiQueues (×3)

Each `MultiQueue` contains N sub-queues, where N controls the parallelism granularity. Sub-queue `i` holds tasks that need `2^i` threads per task. This lets the executor launch kernels with the right thread count per queue.

The three MultiQueues rotate roles each round:

| Role | Description |
|------|-------------|
| **Active** | Tasks being processed this round |
| **Staging** | Accumulates new tasks for the next round |
| **Freeing** | Tasks from the previous round being cleaned up |

After each round, the roles rotate: active → freeing, staging → active, freeing → staging (after cleanup).

### Holder Queue

Holds deferred tasks — tasks that were submitted but depend on unready futures. Each round, the holder queue is drained: tasks whose dependencies have resolved are moved into the staging queue for the next round.

### Free Queue

Holds task memory blocks that have been fully cleaned up and can be recycled by the memory pool.

## Task Fusion

At compile time, Andes fuses adjacent `transform` / `filter` operations into a single task, eliminating intermediate memory traffic. Fusion boundaries (`reduce`, `for_each`, `aggregate`, `subflow`, `device_subflow`, `while_loop`) become the unit of scheduling shown above. See [Flow System — Task Fusion](flow-system.md#task-fusion) for the full rules.

## Memory Management

### Memory Pool

The executor pre-allocates a pool of task blocks (`andesMemPool`). Tasks are allocated from this pool on-device without host involvement. The pool is configured at boot through `andes::runtime_config`:

```cpp
andes::runtime rt(andes::runtime_config{}
    .memory(16ULL << 30)           // total device budget: executor + Gallatin pool
    .max_threads_per_task(1u << 20)  // largest task: 2^20 threads -> 21 size buckets (default 2^31)
    .tasks_per_queue(1u << 20)       // ring depth per bucket (default 100'000'000)
    .pool_capacity(1u << 20)         // total task slots in the pool
    .slots_per_block(1024));         // task slots per pool block (default 1024)
```

See [Quick Start](../getting-started/quickstart.md) for the full boot pattern.

### Gallatin Allocator

For dynamic allocations (futures, aggregation vectors, device-constructed flows), Andes uses the [Gallatin](https://github.com/saltsystemslab/gallatin) GPU memory allocator. Gallatin provides fast, lock-free allocation on the device. `andes::runtime` sizes both from one budget: it builds the executor first, measures its exact footprint, and gives the allocator the rest (`.memory(bytes)`), or auto-sizes the pool to the GPU's free memory when no budget is given. Use `.allocator_memory(bytes)` to set the pool size exactly instead. `rt.executor_bytes()` and `rt.allocator_bytes()` report the split.

## CDP2 Tail-Launch

Andes uses CUDA Dynamic Parallelism (CDP2) with tail-launch semantics. The controller kernel launches the next round's controller as a tail-launch child — this avoids kernel launch overhead from the host and keeps execution entirely on the GPU.

Each round may also launch child kernels for task processing (one per active queue) and for holder queue draining. These are all device-side launches. Some stages skip the controller altogether: a statically simple typed stage (for example `for_each -> transform -> close`) can launch its continuation directly from the finishing kernel, and `wave` / `frontier` chain their own kernels without returning to the controller ([Wave & Frontier](wave-frontier.md)).

## Putting It Together

A typical execution trace for a flow like:

```cpp
flow(rt)
    .for_each(Spawn1000{})
    .transform(Compute{})
    .reduce(Sum{})
```

1. **Round 0**: One task runs `for_each`, producing 1000 new tasks.
2. **Round 1**: 1000 tasks run `transform`. Each thread's output feeds the reducer's accumulation in the same pass (the transform-to-reducer hand-off has no intermediate queue hop, though `reduce` is still a fusion boundary in the formal sense).
3. **Round 2**: The reducer finalizes. If there's a continuation (e.g., a `transform` after the reduce), it's enqueued.
4. **Round 3**: Continuation runs. No new work produced. Execution terminates.

The exact round count depends on the flow structure, data dependencies, and how many tasks produce new work.

## See Also

- [Flow System](flow-system.md) — Building flows and operations
- [Task Execution](task-execution.md) — Block sizes, tiles, parallelism control
- [Performance Stats](stats.md) — Observing round-by-round behavior
- [Device Flows](device-flows.md) — How device-constructed flows interact with the executor
