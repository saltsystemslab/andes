# Task Execution

Understanding how Andes executes flows on the GPU.

## Executor

The executor manages task queues and launches GPU kernels. `andes::runtime` builds it together with the Gallatin allocator, from one device-memory budget:

```cpp
andes::runtime rt;                               // Executor<> + allocator, budget auto-sized to the GPU
auto* executor = rt.executor();                  // device-resident Executor<>*, if you need the pointer
// rt frees the executor and the pool on scope exit.
```

Override sizing through `runtime_config` when you need custom queue or pool dimensions or a fixed budget:

```cpp
andes::runtime rt(andes::runtime_config{}
    .memory(16ULL << 30)                         // executor + allocator, total
    .max_threads_per_task(128)
    .tasks_per_queue(100)
    .pool_capacity(640));
```

For a different executor type use `andes::basic_runtime<Executor<GpuTaskBase*, 256>>`. Extra executors come from `rt.make_executor<E>(cfg)`; their memory is taken from the GPU's remaining free memory (outside the budget), and the runtime frees them in reverse-construction order before tearing down the Gallatin pool.

### Task Submission

Tasks are submitted to the executor; `rt.launch_tasks()` then runs them to completion:

```cpp
auto finalized = my_flow.finalize();
finalized.submit(input_data);
rt.launch_tasks();   // host-blocking; returns when the GPU is idle
```

## Parallelism

### Block Size

Control threads per block:

```cpp
auto flow1 = flow(rt)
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

auto flow1 = flow(rt)
    .transform(TileOp{})
    .block<256>();  // run the transform with 256 threads/block; TileOp
                    // partitions that into 256/32 = 8 tiles per block
```

## Memory Management

### Global Allocator

Andes uses Gallatin for device-side allocation. `andes::runtime` boots it after the executor and gives it the rest of the budget; set `.memory(bytes)` for the total, or `.allocator_memory(bytes)` to size only the pool. A budget too small for the executor plus the allocator's minimum throws `std::runtime_error`.

### Automatic Cleanup

Futures and temporary data are automatically managed:
- Futures are freed when no longer referenced
- Intermediate results are cleaned up after use

## Performance Tips

1. **Maximize fusion**: Chain `transform()` and `filter()` operations
2. **Minimize data movement**: Keep data on device
3. **Use appropriate block sizes**: Typically 128-256 threads
4. **Avoid tiny tasks**: per-task scheduling overhead can dominate the useful work

## Next Steps

- [Flow System](flow-system.md) — fusion rules, operator categories, what creates task boundaries
- [Architecture](architecture.md) — how rounds, queues, and deferred tasks fit together
- [Futures](futures.md) — async result coordination across task boundaries
- [Flow Operators](../api/operators.md) — full operator reference
