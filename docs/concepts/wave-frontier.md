# Wave & Frontier Operations

Andes has two operators for iterative patterns that would otherwise pay one executor round per iteration. Both chain kernels directly on the GPU with CDP2 `cudaStreamTailLaunch`, so no executor round-trip, queue insertion or per-task allocation happens between iterations.

## When to use what

| Pattern | Operator | Example |
|---|---|---|
| One kernel per iteration, repeated until a condition | `wave(F, selector)` | Game of Life, wavefront DP, Smith-Waterman |
| Several kernels per iteration in a fixed order | `wave(A, a_sel, B, b_sel, ...)` | Boruvka phases, RK sub-steps |
| Several kernels, order decided at run time | `wave(wave_phases(A, B, ...), schedule)` | solvers that pick the next step from the current state |
| Fan-out: each entry spawns a variable number of children | `frontier(F, capacity)` | BFS, SSSP, tree traversal |
| General recursion with mixed operators | `recurse(F)` | arbitrary task graphs |

## wave()

A wave runs a functor over `n` logical tasks as one kernel grid, then decides whether to run again and with how many tasks. The wave carries the arguments it was entered with; a *selector* may update them between waves.

```cpp
template<typename F, typename S>
auto wave(F func, S selector);
```

- `func(ctx, args...)` runs once per logical task. `ctx` is a `WaveContext`: `get_task_id()` is the task index in `[0, n)`. The return value is ignored (return `wrap()`).
- `selector(args&...) -> uint32_t` takes the carried arguments **by reference**, may modify them, and returns the next wave's task count. `0` ends the wave.

Execution order:

1. The first wave runs `func` with the entry arguments and the **launching task's width** (1 when the wave is the first operator of a flow submitted from the host; `n` when it follows a `for_each` group of `n` threads).
2. After each wave, the selector runs. The next wave runs with the arguments as the selector left them.
3. When the selector returns 0, the wave ends and the next operator in the flow (if any) receives one task carrying the final arguments.

Each wave starts only after the previous wave's grid has completed, so a wave sees every global-memory write made by the previous one.

### Selector modes

| Form | When the selector runs | Use when |
|---|---|---|
| `selector` (light, default) | Ahead of time: the runtime evaluates it up to 32 times in a row and issues those waves as one batch of tail launches | the selector only reads and updates the carried arguments |
| `wave_static(selector)` | Same as light; an explicit marker that the selector is data-independent | documenting intent |
| `wave_sync(selector)` | On the last block of the finished wave, after a device-wide fence | the selector reads global state written by the wave (convergence flags, counters) |

A light selector must not depend on data the waves write: because it is evaluated ahead of the waves it schedules, it would see stale values. If in doubt, use `wave_sync`; it is correct for every selector, at the cost of one launch per wave instead of one batched issue per 32 waves.

Light and static single-function waves are routed through the same machinery as multi-function waves (one lean kernel per function plus a one-warp issuer). The compile definition `ANDES_WAVE_SINGLE_VIA_MULTI=0` restores the older path in which the functor's own kernel issues the next batch. `wave_sync` waves always use the chained path.

### Example: one wave per generation

```cpp
struct LifeStep {
    uint8_t* a; uint8_t* b;               // two grids, alternated by generation
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int gen, int n_gens) const {
        if (gen < 0) return wrap();        // first wave: launching task's width (1), skip
        const uint64_t cell = ctx.get_task_id();
        const uint8_t* src = (gen % 2 == 0) ? a : b;
        uint8_t*       dst = (gen % 2 == 0) ? b : a;
        dst[cell] = evolve(src, cell);     // user-defined __device__ function
        return wrap();
    }
};

struct NextGen {
    uint32_t n_cells;
    __device__ uint32_t operator()(int& gen, int& n_gens) const {
        ++gen;                             // the next wave sees the new value
        return gen < n_gens ? n_cells : 0u;
    }
};

andes::runtime rt;
auto life = flow(rt).wave(LifeStep{d_a, d_b}, NextGen{n_cells}).finalize();
life.submit(-1, n_gens);                   // gen = -1: the first wave is a no-op
rt.launch_tasks();
```

`NextGen` only touches the carried arguments, so it can be light. See [`examples/game_of_life.cu`](https://github.com/SaltSystemsLab/andes/blob/main/examples/game_of_life.cu) for a complete program.

## Multi-function waves

A multi-function wave runs a sequence of different functors, each as its own kernel, with the same carried arguments. Two forms exist.

### Fixed cycle: `wave(A, a_sel, B, b_sel, ...)`

Functions and selectors come in pairs. The wave runs A, B, ..., A, B, ... in the order given. When the cycle reaches a function, that function's selector runs first and returns its task count; 0 ends the whole wave. Unlike the single-function form, the first phase's count also comes from its selector.

```cpp
struct Scale  { float* v; template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& c, uint32_t, uint32_t) const { v[c.get_task_id()] *= 0.5f; return wrap(); } };
struct Shift  { float* v; template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& c, uint32_t, uint32_t) const { v[c.get_task_id()] += 1.0f; return wrap(); } };

// args: (step, n_steps)
struct StartStep { uint32_t n; __device__ uint32_t operator()(uint32_t& step, uint32_t& n_steps) const { return step < n_steps ? n : 0u; } };
struct EndStep   { uint32_t n; __device__ uint32_t operator()(uint32_t& step, uint32_t&)        const { ++step; return n; } };

auto f = flow(rt).wave(Scale{d_v}, StartStep{n}, Shift{d_v}, EndStep{n}).finalize();
f.submit(0u, 100u);        // Scale, Shift, Scale, Shift, ... 100 times each
rt.launch_tasks();
```

### Run-time schedule: `wave(wave_phases(F0, F1, ...), schedule)`

`schedule(args&...) -> andes::WaveStep{fn, n}` runs before every phase, including the first, and names the function index and task count of the next phase. `n == 0` ends the wave; `fn` must be less than the number of functions (checked under `ANDES_DEBUG`).

```cpp
// Run Scale twice, then Shift once, until step reaches limit.
struct TwoToOne {
    uint32_t n;
    __device__ andes::WaveStep operator()(uint32_t& step, uint32_t& limit) const {
        if (step >= limit) return andes::WaveStep{0, 0};
        const uint32_t fn = (step % 3u == 2u) ? 1u : 0u;
        ++step;
        return andes::WaveStep{fn, n};
    }
};

auto g = flow(rt).wave(andes::wave_phases(Scale{d_v}, Shift{d_v}), TwoToOne{n}).finalize();
g.submit(0u, 60u);
rt.launch_tasks();
```

### Semantics shared by both forms

- **Ordering.** Phases run strictly in schedule order, and phase *i+1* starts after phase *i*'s grid has completed, so it sees all of phase *i*'s writes.
- **Selectors and schedules.** A plain selector or schedule is evaluated ahead of time for up to 32 phases and must depend only on the carried arguments. Wrap it in `wave_sync(...)` when it reads what the previous phase wrote; for a cycle, wrapping any one selector makes the whole cycle evaluate one phase at a time.
- **Kernels.** Each function compiles to its own phase kernel containing only that functor and a grid-stride loop, so it has its own register count and no run-time dispatch. A one-warp issuer kernel evaluates the schedule and launches the batch of phases; for a cycle the function order is resolved at compile time.
- **Continuation.** When the wave ends, the next operator receives one task with the final carried arguments.
- **Large counts.** When a phase's task count exceeds what one grid can hold, the grid is capped and the phase kernel loops over the remaining tasks.

See [`correctness_tests/static_test_lib/multi_wave_wrapper.cu`](https://github.com/SaltSystemsLab/andes/blob/main/correctness_tests/static_test_lib/multi_wave_wrapper.cu) for tested patterns, including a sync schedule that reads a counter the phases update.

### WaveContext methods

| Method | Meaning |
|---|---|
| `get_task_id()` | logical task index within the current wave |
| `get_block_rank()` | thread rank within the task's `.block<N>()` team |
| `get_block_team()`, `get_tile_team<N>()` | cooperative-groups handles for the task's team |
| `allocate(n_bytes)` | per-task shared-memory scratch, reset between grid-stride iterations |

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
auto f = flow(rt)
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

auto bfs = flow(rt).frontier(BFS{}, Capacity{}).finalize();
bfs.submit(v0_start, v0_end, 1U);
rt.launch_tasks();
```
