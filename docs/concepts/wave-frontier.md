# Wave & Frontier Operations

Andes provides two specialized operations that bypass the executor's round-trip overhead for self-recursive patterns. Both use CDP2 `cudaStreamTailLaunch` to chain kernel launches directly on the GPU.

## When to Use What

| Pattern | Operation | Example |
|---------|-----------|---------|
| Serial chain: one wave spawns the next | `wave()` | Game of Life, wavefront DP |
| Fan-out: many threads spawn many children | `frontier()` | BFS, SSSP, tree traversal |
| General recursion with mixed operations | `recurse()` | Arbitrary task graphs |

## wave()

The `wave()` operation is designed for **wavefront patterns** where each round of parallel work spawns exactly one next round. Instead of returning to the executor between rounds, the kernel tail-launches itself.

### How It Works

1. `wave(func, selector)` takes both the wavefront functor *and* a selector functor. The selector runs at submission and returns the size of the first wave.
2. The executor launches the first wave kernel (fire-and-forget) with that size.
3. The kernel runs the functor once per logical task across all threads in the wave.
4. The **selector** then runs: it receives the wave's carried arguments *by mutable reference*, advances them for the next round, and returns the next wave's thread count.
5. If the selector returns a non-zero count, the kernel tail-launches itself with the advanced arguments; a return of `0` terminates the chain.
6. The executor resumes normal operation.

There is no `ctx.next_wave` — the selector alone drives the loop.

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
    __device__ CudaTuple<> operator()(Ctx& ctx, int* data, uint32_t n, int waveId) {
        uint32_t tid = ctx.get_task_id();
        if (waveId >= 0 && tid < n) {
            // ... process element `tid` for wave `waveId` ...
        }
        ctx.kill_task();
        return wrap();
    }
};

// Selector: receives the carried arguments *by mutable reference*, advances
// them for the next wave, and returns the next wave's thread count (0 = stop).
struct NextSize {
    uint32_t n;
    int total_waves;
    __device__ uint32_t operator()(int* /*data*/, uint32_t /*n*/, int& waveId) const {
        ++waveId;                                   // advance carried state
        return (waveId < total_waves) ? n : 0u;     // 0 terminates the chain
    }
};

auto wf = flow(executor)
    .wave(Wavefront{}, wave_sync(NextSize{n, total_waves}))
    .block<32>()
    .finalize();
wf.submit(data, n, -1);        // waveId starts at -1; first wave is a warm-up
executor->launch_tasks();
```

The selector runs *between* waves. Plain, it runs on block 0 thread 0; wrapped with
`wave_sync(...)` (as above) it runs on the last block to finish, so it may safely
read global state the wave's body just wrote.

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

