# Task Execution

Understanding how Andes executes flows on the GPU.

## Executor

The executor manages task queues and launches GPU kernels. The simplest way to stand one up is `AndesSystem`, which RAII-wraps the executor and the Gallatin allocator together:

```cpp
using TestExecutor = Executor<GpuTaskBase*>;

AndesSystem<TestExecutor> sys;          // boots with sensible H200-class defaults
TestExecutor* executor = sys.executor;
```

Need custom sizing? Pass an `AndesParams`:

```cpp
AndesParams params;
params.n_queues        = 3;
params.tasks_per_queue = 100;
params.blocks_in_pool  = 10;
params.slots_per_block = 64;
AndesSystem<TestExecutor> sys{params};
```

### Task Submission

Tasks are submitted to the executor; `launch_tasks()` then runs them to completion:

```cpp
auto finalized = my_flow.finalize();
finalized.submit(input_data);
executor->launch_tasks();   // host-blocking; returns when the GPU is idle
```

## Parallelism

### Block Size

Control threads per block:

```cpp
auto flow1 = flow(executor)
    .transform(MyOp{})
    .block<256>();  // 256 threads per block
```

### Sub-Block Tiles

Use cooperative groups for thread cooperation within a block. The tile
width is a template argument on the context method — there is no `.tile<N>()`
flow modifier:

```cpp
struct TileOp {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        // Sub-block tile of 32 threads partitioned off the current block team.
        // N must be a power-of-2 divisor of the active block_size.
        auto tile = ctx.template get_tile_team<32>();
        int sum = cooperative_groups::reduce(tile, x, cg::plus<int>());
        return wrap(sum);
    }
};

auto flow1 = flow(executor)
    .transform(TileOp{})
    .block<256>();  // run the transform with 256 threads/block; TileOp
                    // partitions that into 256/32 = 8 tiles per block
```

## Memory Management

### Global Allocator

Andes uses Gallatin for device-side allocation. `AndesSystem` boots it for you; the default pool is 8 GB. Override via `AndesParams::gallatin_bytes` if your workload needs more (or less).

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

- [Flow System](flow-system.md) — fusion rules, operator categories, what creates task boundaries
- [Architecture](architecture.md) — how rounds, queues, and deferred tasks fit together
- [Futures](futures.md) — async result coordination across task boundaries
- [Flow Operators](../api/operators.md) — full operator reference
