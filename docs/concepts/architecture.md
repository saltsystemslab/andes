# Architecture

This page describes how Andes executes work on the GPU. Understanding the executor's round-based model helps when reasoning about performance, debugging task ordering, or interpreting stats output.

## The Executor

The executor is the runtime engine. It manages task queues, launches kernels, and schedules work in rounds until all tasks drain. From the host, a single call drives the entire execution:

```cpp
executor->launch_tasks();
cudaDeviceSynchronize();
```

Internally, `launch_tasks()` starts a persistent controller kernel on the GPU. This controller runs rounds until no work remains — there are no host round-trips during execution.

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

At compile time, Andes analyzes the flow chain and fuses adjacent compatible operations into single tasks. This reduces kernel launch overhead and intermediate memory traffic.

**Fusable operations**: `transform`, `filter`

**Fusion boundaries** (non-fusable): `reduce`, `for_each`, `aggregate`, `subflow`, `device_subflow`, `while_loop`

```cpp
auto my_flow = flow(executor)
    .transform(A{})    // ┐
    .transform(B{})    // ├─ Fused into one task
    .filter(C{})       // ┘
    .reduce(R{})       // Boundary — starts new task
    .transform(D{});   // Separate task
```

Fusion happens during `finalize()`. The fused task executes all operations in sequence within a single thread, avoiding global memory round-trips between them.

## Memory Management

### Memory Pool

The executor pre-allocates a pool of task blocks (`andesMemPool`). Tasks are allocated from this pool on-device without host involvement. The pool is configured at executor creation:

```cpp
auto* executor = Executor::generate_on_device(
    3,      // n_queues — sub-queues per MultiQueue
    100,    // tasks_per_queue — capacity per sub-queue
    10,     // blocks_in_pool — memory pool blocks
    64      // slots_per_block — task slots per block
);
```

### Gallatin Allocator

For dynamic allocations (futures, aggregation vectors, device-constructed flows), Andes uses the [Gallatin](https://github.com/saltsystemslab/gallatin) GPU memory allocator. Gallatin provides fast, lock-free allocation on the device.

```cpp
init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);  // 8 GB pool
```

## CDP2 Tail-Launch

Andes uses CUDA Dynamic Parallelism (CDP2) with tail-launch semantics. The controller kernel launches the next round's controller as a tail-launch child — this avoids kernel launch overhead from the host and keeps execution entirely on the GPU.

Each round may also launch child kernels for task processing (one per active queue) and for holder queue draining. These are all device-side launches.

## Putting It Together

A typical execution trace for a flow like:

```cpp
flow(executor)
    .for_each(Spawn1000{})
    .transform(Compute{})
    .reduce(Sum{})
```

1. **Round 0**: One task runs `for_each`, producing 1000 new tasks.
2. **Round 1**: 1000 tasks run the fused `transform + reduce` (the transform and reduce's accumulation are fused). The reducer collects partial results.
3. **Round 2**: The reducer finalizes. If there's a continuation (e.g., a `transform` after the reduce), it's enqueued.
4. **Round 3**: Continuation runs. No new work produced. Execution terminates.

The exact round count depends on the flow structure, data dependencies, and how many tasks produce new work.

## See Also

- [Flow System](flow-system.md) — Building flows and operations
- [Task Execution](task-execution.md) — Block sizes, tiles, parallelism control
- [Performance Stats](stats.md) — Observing round-by-round behavior
- [Device Flows](device-flows.md) — How device-constructed flows interact with the executor
