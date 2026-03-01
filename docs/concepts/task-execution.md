# Task Execution

Understanding how Andes executes flows on the GPU.

## Executor

The executor manages task queues and launches GPU kernels:

```cpp
using TestExecutor = Executor<GpuTaskBase*, TestContext>;

TestExecutor* executor = TestExecutor::generate_on_device(
    3,      // n_queues: number of task queues
    100,    // tasks_per_queue: queue capacity
    10,     // blocks_in_pool: metadata blocks
    64      // slots_per_block: metadata slots
);
```

### Task Submission

Tasks are submitted to the executor and executed asynchronously:

```cpp
auto finalized = my_flow.finalize();
finalized.submit(input_data);
executor->launch_tasks();  // Non-blocking
cudaDeviceSynchronize();   // Wait for completion
```

## Task Fusion

### Fused Groups

Operations are grouped into fused tasks based on fusability:

```cpp
auto flow1 = flow(executor)
    .transform(A{})    // Fused group 1
    .transform(B{})    // Fused group 1
    .reduce(R{})       // Task 2 (non-fusable)
    .transform(C{});   // Fused group 3
```

This creates 3 GPU kernel launches instead of 4.

### Fusion Rules

**Fusable:**
- `transform()` with `transform()`
- `transform()` with `filter()`
- `filter()` with `transform()`
- `filter()` with `filter()`

**Not fusable:**
- Any operation with `reduce()`, `for_each()`, `aggregate()`, `subflow()`, or `while_loop()`

### Benefits

- Fewer kernel launches
- Reduced memory traffic
- Better cache utilization
- Higher throughput

## Parallelism

### Block Size

Control threads per block:

```cpp
auto flow1 = flow(executor)
    .transform(MyOp{})
    .block<256>();  // 256 threads per block
```

### Tile Size

Use cooperative groups for thread cooperation:

```cpp
struct TileOp {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        auto tile = ctx.get_tile_team();
        int sum = cooperative_groups::reduce(tile, x, cg::plus<int>());
        return wrap(sum);
    }
};

auto flow1 = flow(executor)
    .transform(TileOp{})
    .tile<32>();  // 32 threads per tile
```

## Task Dependencies

### Sequential Execution

Non-fusable operations create task boundaries and dependencies:

```cpp
auto flow1 = flow(executor)
    .transform(A{})    // Task 1
    .reduce(R{})       // Task 2 (waits for Task 1)
    .transform(B{});   // Task 3 (waits for Task 2)
```

### Subflows

Subflows execute asynchronously and return futures:

```cpp
auto sub = flow(executor)
    .transform(SubOp{});

auto main = flow(executor)
    .subflow(sub)      // Launches subflow asynchronously
    .transform(Next{}); // Waits for subflow completion
```

### While Loops

While loops re-enqueue tasks based on conditions:

```cpp
auto body = flow(executor).transform(Decrement{});

auto loop = flow(executor)
    .while_loop(GreaterThanZero{}, body);  // Loops until condition false
```

## Memory Management

### Global Allocator

Andes uses a global allocator for device memory:

```cpp
init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);  // 8GB, seed=42
```

### Automatic Cleanup

Futures and temporary data are automatically managed:
- Futures are freed when no longer referenced
- Intermediate results are cleaned up after use

## Performance Tips

1. **Maximize fusion**: Chain `transform()` and `filter()` operations
2. **Minimize data movement**: Keep data on device
3. **Use appropriate block sizes**: Typically 128-256 threads
4. **Avoid small tasks**: Fusion overhead can dominate for tiny operations
5. **Profile**: Use CUDA profiling tools to identify bottlenecks

## Next Steps

- Learn about [Futures](futures.md)
- See [Flow Operators](../api/operators.md)
- Explore [Advanced Patterns](../examples/advanced.md)
