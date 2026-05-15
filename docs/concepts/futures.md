# Futures

Futures enable asynchronous task execution and result retrieval in Andes.

## DeviceFuture

A `DeviceFuture<ResultTypes...>` represents a value that will be available after an asynchronous operation completes. It lives in device memory and is used internally by subflows, while loops, and device-constructed flows.

Key fields:

- **result** — A `CudaTuple<ResultTypes...>` holding the output once ready
- **ready** — `true` iff a real result was written via `set()`
- **was_skipped** — `true` iff the chain owing this future was skipped (a user `filter` dropped every task that would have written the future, or `set_skipped()` was called explicitly, or the host finalize stamped it post-`launch_tasks`)
- **parent_reducer** — If set, the parent reducer's pending count is decremented when the result arrives (used for `for_each` + subflow coordination)
- **chained_future** — If set, the result (or the skip) is automatically propagated to another future (used when a device_subflow is the last operation in a chain)

### Terminal states

After `launch_tasks()` returns, every tracked future is in exactly one of:

| `ready` | `was_skipped` | meaning                                                                                                          |
|---------|---------------|------------------------------------------------------------------------------------------------------------------|
| `true`  | `false`       | real result available; `handle.get()` returns it                                                                 |
| `false` | `true`        | chain was skipped (filter dropped everything, or no terminal task reached); `handle.get()` returns the zero-init |
| `false` | `false`       | `launch_tasks()` wasn't called — `handle.get()` throws                                                            |

`ready` strictly means "a real `set()` happened". Downstream task `ready()` checks accept either state as "resolved": the holder-queue drain submits if `was_skipped=false` and cancels the chain if `was_skipped=true`.

## Getting Results

### finalize_with_result()

Use `finalize_with_result()` to get a handle for retrieving results:

```cpp
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(input);
executor->launch_tasks();

// After launch_tasks, the handle is finalized. get() returns the result
// type directly: T for one result, std::tuple<T1, T2, ...> for many.
int value = handle.get();

// Check was_skipped if you need to distinguish "real zero" from
// "chain produced nothing" (e.g. an upstream filter dropped everything).
if (handle.was_skipped()) { /* default value, not a real result */ }
```

### finalize()

Use `finalize()` when you don't need the result:

```cpp
auto finalized = my_flow.finalize();
finalized.submit(input);
executor->launch_tasks();
// No result retrieval
```

## Subflow Futures

Subflows return `DeviceFuture` pointers that are automatically unwrapped:

```cpp
auto sub = flow(executor)
    .transform(MultiplyTwo{});

auto main = flow(executor)
    .subflow(sub)           // Returns DeviceFuture<int>*
    .transform(AddOne{});   // Receives int (unwrapped)
```

The system automatically:
1. Creates a `DeviceFuture` for the subflow result
2. Defers the next operation until the future is ready
3. Unwraps the future before passing to the next operation

## Nested Futures

Futures can be nested (e.g., while loops with subflows):

```cpp
auto inner = flow(executor)
    .while_loop(Condition{}, Body{});  // Returns DeviceFuture

auto outer = flow(executor)
    .subflow(inner)         // Returns DeviceFuture<DeviceFuture<...>*>*
    .transform(Process{});  // Receives fully unwrapped values
```

The `unwrap_all()` method recursively unwraps nested futures:

```cpp
// In ArgPack
auto unwrapped = args.unwrap_all();  // Recursively unwraps all futures
```

## Future Lifecycle

### Creation

Futures are created automatically for:
- Subflows
- While loop bodies
- Operations that need result retrieval

### Waiting

Operations automatically wait for futures to be ready:

```cpp
auto sub = flow(executor).transform(SlowOp{});

auto main = flow(executor)
    .subflow(sub)
    .transform(FastOp{});  // Waits for sub to complete
```

### Cleanup

Futures are automatically freed when:
- `flow_managed = true`: Freed by the flow system
- `flow_managed = false`: Managed by user code

## Synchronization

### Device Synchronization

`launch_tasks()` is host-blocking — it already calls `cudaDeviceSynchronize()` internally. By the time it returns, every future produced by submitted tasks is ready:

```cpp
executor->launch_tasks();   // blocks until all kernels complete
// futures are now ready to read
```

### Future Readiness

Check if a future is ready:

```cpp
DeviceFuture<int>* future = ...;
if (future->is_ready()) {
    int value = future->result.template get<0>();
}
```

## Deferred Execution

Tasks can be deferred until futures are ready:

```cpp
// In task execution
ctx.executor->defer(continuation_task);  // Executes when dependencies ready
```

The executor manages deferred tasks and launches them when their futures are ready.

## Best Practices

1. **Use finalize_with_result() only when needed**: Adds overhead for result retrieval
2. **Let the system manage futures**: Don't manually create/free futures
3. **Avoid polling**: Use deferred execution instead of checking `is_ready()`
4. **Minimize host-device transfers**: Keep data on device when possible

## Example: Complex Future Chain

```cpp
// Subflow that returns a value
auto sub1 = flow(executor)
    .transform(ProcessData{});

// Another subflow
auto sub2 = flow(executor)
    .transform(MoreProcessing{});

// Main flow chains subflows
auto main = flow(executor)
    .subflow(sub1)          // Future 1
    .subflow(sub2)          // Future 2 (waits for Future 1)
    .transform(Combine{});  // Waits for Future 2

auto finalized = main.finalize_with_result();
auto handle = finalized.submit(input);
executor->launch_tasks();   // blocks until the chain drains

auto result = handle.get();
```

## Next Steps

- See [Flow Operators](../api/operators.md) for operations that use futures
- See [Device Flows](device-flows.md) for runtime-constructed flow patterns that depend on futures
- Check the [Full API Reference](../doxygen/html/index.html) for implementation details
