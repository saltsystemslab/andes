# Device Flows

Most GPU task-graph frameworks construct their graphs on the host. Andes can also construct flows *on the device* — a running task can build a new flow, submit it, and coordinate the result through a `DeviceFuture`. This enables recursive and data-dependent graph construction without returning to the CPU.

## The `device_subflow` operation

The `device_subflow` operation lets a device functor construct and launch an entirely new flow. The system handles future allocation, result propagation, and deferred execution for you.

```cpp
auto my_flow = flow(rt)
    .device_subflow(MyDeviceFunctor{})
    .transform(UseResult{});  // receives the subflow's output
```

The functor runs on the GPU, builds a flow, submits it, and returns a `DeviceFuture*`. The next operation in the chain waits for that future automatically.

## Writing a device_subflow Functor

A device_subflow functor must:

1. Be marked `__device__`
2. Accept `Context&` as the first parameter
3. Return a `DeviceFuture<...>*` (explicit return type — not `auto`)
4. Build a flow using `flow(ctx.executor)`
5. Finalize with `device_finalize()` instead of `finalize()`

```cpp
struct SpawnSubwork {
    template<typename Context>
    __device__ DeviceFuture<int>* operator()(Context& ctx, int x) const {
        // Build a flow on-device
        auto sub = flow(ctx.executor)
            .transform(AddOne{});

        // Finalize for device-side execution
        auto fin = sub.device_finalize();

        // Allocate a future for the result
        auto* future = decltype(fin)::template make_future<int>();

        // Submit with the future and current round
        fin.submit_with_future(ctx.round, future, x);

        return future;
    }
};
```

The flow after `device_subflow` receives the unwrapped result — in this case, an `int`.

## DeviceFinalizedFlow

`device_finalize()` returns a `DeviceFinalizedFlow`, the device-side equivalent of `FinalizedFlow`. It provides three methods:

| Method | Description |
|--------|-------------|
| `submit(round, args...)` | Fire-and-forget submission |
| `submit_with_future(round, future, args...)` | Submit with a future for result retrieval |
| `make_future<ResultTypes...>()` | Static: allocate a `DeviceFuture` on the device heap; call it as `decltype(fin)::template make_future<T...>()` |

The `round` parameter comes from `ctx.round` and ensures the submitted work enters the executor's scheduling at the correct point.

## Submit-or-Defer

When a task is submitted, it may depend on futures that aren't ready yet. `DeviceFinalizedFlow` handles this automatically:

- If all inputs are ready → the task is submitted to the executor immediately
- If any input is an unready future → the task is deferred to the holder queue

The holder queue is drained each round. Deferred tasks are re-checked and submitted once their dependencies resolve. This means you never need to poll or spin-wait on futures.

## DeviceFuture

`DeviceFuture<ResultTypes...>` holds a result that will be written asynchronously:

```cpp
auto* future = decltype(fin)::template make_future<int, float>();   // fin = sub.device_finalize()
```

Key behaviors:

- **Automatic propagation**: When a `device_subflow` is the last operation in a chain, its future is chained to the parent's future — the result propagates without extra tasks.
- **Reducer coordination**: If the device_subflow is inside a `for_each`, the parent's reducer is notified when each future completes, so the parent knows when all spawned subflows have finished.
- **Memory**: Futures allocated with `make_future` use the Gallatin device allocator. Flow-managed futures are freed automatically.

## Example: Recursive Task Spawning

A task that conditionally spawns more work:

```cpp
struct RecursiveSplit {
    template<typename Context>
    __device__ DeviceFuture<int>* operator()(Context& ctx, int n) const {
        auto sub = flow(ctx.executor)
            .transform(HalveAndProcess{});
        auto fin = sub.device_finalize();
        auto* future = decltype(fin)::template make_future<int>();

        if (n <= 1) {
            future->set(wrap(n));    // base case: resolve the future directly
            return future;
        }
        fin.submit_with_future(ctx.round, future, n);
        return future;
    }
};
```

## Example: Data-Dependent Branching

Choose different flows based on runtime data:

```cpp
struct AdaptiveProcessor {
    template<typename Context>
    __device__ DeviceFuture<int>* operator()(Context& ctx, int x) const {
        if (x > threshold) {
            auto fin = flow(ctx.executor).transform(HeavyCompute{}).device_finalize();
            auto* future = decltype(fin)::template make_future<int>();
            fin.submit_with_future(ctx.round, future, x);
            return future;
        } else {
            auto fin = flow(ctx.executor).transform(LightCompute{}).device_finalize();
            auto* future = decltype(fin)::template make_future<int>();
            fin.submit_with_future(ctx.round, future, x);
            return future;
        }
    }
};
```

## Constraints

- **Explicit return types**: The functor's return type must be spelled out (e.g., `DeviceFuture<int>*`). Using `auto` as the return type causes a compile error, because the type deduction system needs to see the result types at compile time.
- **No host-side types**: `device_finalize()` produces a `DeviceFinalizedFlow`, not a `FinalizedFlow`. The device-side version avoids `std::shared_ptr` and other host-only constructs.
- **Round parameter**: Always pass `ctx.round` to `submit()` / `submit_with_future()`. This ensures correct scheduling relative to the current executor round.

## Comparison with subflow

| Feature | `subflow` | `device_subflow` |
|---------|-----------|-------------------|
| Flow construction | Host (compile-time) | Device (runtime) |
| Flow structure | Fixed at compile time | Data-dependent |
| Nesting | Arbitrary | Arbitrary |
| Result handling | Automatic | Via `DeviceFuture` |
| Use case | Known structure | Adaptive/recursive algorithms |

Use `subflow` when the nested flow's structure is known ahead of time. Use `device_subflow` when the structure depends on runtime data — different branches, recursive decomposition, or dynamically chosen pipelines.

## See Also

- [Flow System](flow-system.md) — Core flow concepts
- [Futures](futures.md) — Future mechanics and lifecycle
- [Architecture](architecture.md) — How the executor processes rounds and deferred tasks
- [API Reference: device_subflow](../api/operators.md#device_subflow) — Operator signature
