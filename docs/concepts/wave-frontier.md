# Wave & Frontier Operations

Andes provides two specialized operations that bypass the executor's round-trip overhead for self-recursive patterns. Both use CDP2 `cudaStreamTailLaunch` to chain kernel launches directly on the GPU.

## When to Use What

| Pattern | Operation | Example |
|---------|-----------|---------|
| Serial chain: one wave spawns the next | `wave()` | Smith-Waterman, wavefront DP |
| Fan-out: many threads spawn many children | `frontier()` | BFS, SSSP, tree traversal |
| Multi-phase pipeline with fixed structure | `multi_wave()` | miniWeather, Borůvka MST |
| General recursion with mixed operations | `recurse()` | Arbitrary task graphs |

## wave()

The `wave()` operation is designed for **wavefront patterns** where each round of parallel work spawns exactly one next round. Instead of returning to the executor between rounds, the kernel tail-launches itself.

### How It Works

1. `wave(func, selector)` takes both the wavefront functor *and* a selector functor — the selector runs at submission and returns the size of the first wave.
2. The executor launches the first wave kernel (fire-and-forget) with the size the selector returned.
3. The kernel runs the functor across all threads in the wave.
4. One thread calls `ctx.next_wave(dims, args...)` to set up the next round.
5. The kernel tail-launches itself with the new parameters.
6. When no `next_wave()` is called, the chain terminates.
7. The executor resumes normal operation.

### Overhead Eliminated

Per wave, compared to `recurse()`:

- No `executor_main_kernel` relaunch
- No `clean_tasks_kernel`
- No `global_malloc` / `global_free` per task
- No queue insertion
- No virtual dispatch

### Example

```cpp
struct Wavefront {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int* data, uint32_t n, uint32_t waveId) {
        uint32_t tid = ctx.get_task_id();
        // ... process element ...

        if (tid == 0) {
            uint32_t nextWave = waveId + 1;
            if (nextWave < totalWaves) {
                ctx.next_wave(DIMS<1>(nextWaveSize), data, n, nextWave);
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

// Selector for the *initial* wave: receives the same arguments as the
// wave functor and returns the thread count. Subsequent waves get their
// size from ctx.next_wave(...) calls inside the functor.
struct InitialSize {
    __device__ uint32_t operator()(int* /*data*/, uint32_t n, uint32_t /*waveId*/) const {
        return n;
    }
};

auto wf = flow(executor)
    .wave(Wavefront{}, InitialSize{})
    .block<32>()
    .finalize();
wf.submit(data, n, 0U);
executor->launch_tasks();
```

If you need the selector to read state written by the prior wave (i.e. you're chaining waves and the next size depends on what the body just wrote), wrap it with `wave_sync(...)` so it runs on the last finishing block rather than at block 0 thread 0. See `multi_wave` below for the same pattern across phases.

## frontier()

The `frontier()` operation is designed for **recursive fan-out patterns** where many threads each spawn variable numbers of children. It maintains a double-buffered queue of work items entirely on the GPU.

### How It Works

1. The executor launches the first frontier kernel (fire-and-forget)
2. Each thread reads its entry from the current buffer
3. Threads process their entries and write children to the next buffer via `ctx.spawn()` or `ctx.reserve()`/`ctx.write()`
4. A controller kernel swaps buffers and relaunches if the next buffer is non-empty
5. When the frontier drains (no children), buffers are freed automatically
6. Entries that don't call `ctx.kill_task()` produce continuation tasks into the flow chain

### Overhead Eliminated

Compared to `recurse()`:

- **Zero per-task allocation**: entries are stored in pre-allocated buffers
- **No executor round-trip**: controller kernel relaunches directly
- **No virtual dispatch**: fully typed kernel
- **No queue insertion overhead**: simple atomic counter + buffer write
- **Automatic cleanup**: buffers freed via Gallatin when frontier drains

### Capacity Functor

The second argument to `frontier()` is a capacity functor that determines the buffer size. It receives the same arguments as the main functor:

```cpp
struct MyCapacity {
    __device__ uint32_t operator()(/* same args as functor */) {
        return expected_max_frontier_size;
    }
};
```

### Spawning Children

Two patterns for writing to the next frontier:

**Simple (one at a time):**
```cpp
ctx.spawn(arg1, arg2, arg3);  // One atomic per spawn
```

**Batched (recommended for multiple children):**
```cpp
uint32_t base = ctx.reserve(n);     // One atomic for n slots
for (uint32_t i = 0; i < n; i++) {
    ctx.write(base + i, arg1_i, arg2_i, arg3_i);
}
```

The batched pattern reduces atomic contention significantly — use it whenever spawning multiple children per entry.

### Continuation into Flow Chain

Entries that do **not** call `ctx.kill_task()` produce continuation tasks:

```cpp
auto f = flow(executor)
    .frontier(MyFunctor{}, MyCapacity{})
    .reduce(SumReducer{})
    .finalize_with_result();
```

Each frontier entry that returns without killing creates a task at the next flow stage (reduce), carrying the functor's return value.

### Performance Tips

!!! tip "Keep entries small"
    Each frontier entry is an `ArgPack` stored in the buffer. Store constant data (graph structures, lookup tables) in `__device__` globals rather than per-entry arguments.

!!! tip "Use `reserve()` + `write()` for batched spawns"
    One `reserve(n)` call does a single `atomicAdd` for `n` slots. Calling `spawn()` in a loop does `n` separate atomics.

!!! tip "Size buffers appropriately"
    The capacity functor runs once at frontier creation. Over-sizing wastes memory; under-sizing silently drops entries. For graph algorithms, `n_edges / GRAIN` is a safe upper bound.

### Example: BFS with Coarse-Grained Frontier

```cpp
constexpr uint32_t GRAIN = 8;
__device__ GraphCSR d_graph;

struct BFS {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t start, uint32_t end, uint32_t round) {
        for (uint32_t i = start; i < end; i++) {
            uint32_t v = d_graph.col_indices[i];
            if (atomicCAS(&d_graph.round_found[v], ~0U, round) == ~0U) {
                uint32_t ns = d_graph.row_offsets[v];
                uint32_t ne = d_graph.row_offsets[v + 1];
                if (ne > ns) {
                    uint32_t n = (ne - ns + GRAIN - 1) / GRAIN;
                    uint32_t base = ctx.reserve(n);
                    for (uint32_t t = 0; t < n; t++) {
                        uint32_t ts = ns + t * GRAIN;
                        ctx.write(base + t, ts, min(ts + GRAIN, ne), round + 1);
                    }
                }
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

struct Capacity {
    __device__ uint32_t operator()(uint32_t, uint32_t, uint32_t) {
        return (d_graph.n_edges + GRAIN - 1) / GRAIN;
    }
};

auto bfs = flow(executor).frontier(BFS{}, Capacity{}).finalize();
bfs.submit(v0_start, v0_end, 1U);
executor->launch_tasks();
```

## multi_wave()

The `multi_wave()` operation extends `wave()` to support **multi-phase pipelines** where each phase is a different kernel with a different thread count. Phases chain via CDP2 tail-launch with no executor round-trip.

### How It Works

1. Phase 0's selector runs at launch time, returning the initial thread count
2. Phase 0's kernel runs across all threads
3. Phase 1's selector runs (inside phase 0's kernel), returning phase 1's thread count
4. Phase 1's kernel tail-launches and runs
5. ... continues through all phases
6. The last phase wraps around to phase 0 if its selector returns nonzero

### Selector Semantics

Each phase's selector returns the thread count for **its own phase**. The framework shifts internally: phase I's selector runs after phase I-1's kernel.

Two modes:
- **Light**: block 0 thread 0 runs the selector. Fast but cannot safely read global state written by the current phase's functor (other blocks may not have finished).
- **Sync** (`wave_sync()`): atomic block counter ensures the last block runs the selector. All blocks have completed and their `__threadfence()` has executed. Safe to read any global state.

### Memory Ordering

The framework inserts `__threadfence()` before and after each phase's functor to ensure memory visibility across phases. This is necessary because CDP2 tail-launch ordering alone does not guarantee memory visibility without explicit fences.

### Grid-Stride Loops

When a phase's thread count exceeds `max_blocks * blockDim`, the framework caps the grid and uses a grid-stride loop. This reduces CDP2 launch overhead for large phases while handling arbitrary task counts.

### Example: miniWeather RK3 Timestep

Each timestep has 6 sub-steps × 4 operations = 24 phases:

```cpp
auto flow_xz = flow(executor).multi_wave(
    // X sub-step 1: Halo → Flux → Tend → Apply
    wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,0,1,3})),
    wave_phase(WaveFluxX{}, SelFluxX{}),
    wave_phase(WaveTendX{}, SelTend{}),
    wave_phase(WaveApply{}, wave_sync(SelApply{})),
    // X sub-step 2
    wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,1,1,2})),
    wave_phase(WaveFluxX{}, SelFluxX{}),
    wave_phase(WaveTendX{}, SelTend{}),
    wave_phase(WaveApply{}, wave_sync(SelApply{})),
    // ... 4 more sub-steps ...
    wave_phase(WaveNoop{},  wave_sync(SelDone{}))  // terminate
).finalize();
```

The Halo selectors configure buffer pointers for each sub-step. Flux and Tend selectors return constant thread counts (light). Apply selectors use `wave_sync` because the next Halo selector reads state written by Apply.

### Performance

For miniWeather (2000×2000 grid, 600 timesteps):

| Version | Time |
|---------|------|
| Raw CUDA (host launch) | 7.9s |
| multi_wave (mixed sync/light) | 8.7s |
| Andes executor (recurse + subflow) | 9.0s |

The multi_wave eliminates ~14,400 executor round-trips, closing half the gap to raw CUDA. The remaining overhead is from `__threadfence()` calls required for CDP2 memory ordering.
