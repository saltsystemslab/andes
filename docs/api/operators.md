# Flow Operators

Complete reference for all flow operators in Andes.

Operator functors can be either struct types or `[] __device__` lambdas
— the examples below use structs for spelling out the full signature,
but every operator accepts the lambda form too. See
[Writing Functors](../concepts/writing-functors.md) for the lambda
idiom, the auto-wrap rules, the compile-time diagnostic, and the two
spots where a struct is still required (`make_reducer` and
`ctx.subtask`).

## transform()

Apply a function to transform each input value.

**Signature:**
```cpp
template<typename Func>
auto transform(Func func)
```

**Returns:** A bare value (single output) or `CudaTuple` via `wrap(...)` (multi-value output). `transform` is the only operator that auto-wraps a bare return — for `filter` you return `bool`, for `for_each` `DIMS<N>(...)`, for `reduce` whatever your reducer expects, and so on.

**Fusable:** Yes

**Example:**
```cpp
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

auto flow1 = flow(executor).transform(AddOne{});
```

**Multi-value output:**
```cpp
struct SplitValue {
    template<typename Context>
    __device__ CudaTuple<int, float> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2.0f);
    }
};
```

---

## filter()

Keep only elements that match a condition.

**Signature:**
```cpp
template<typename Func>
auto filter(Func func)
```

**Returns:** `bool`

**Fusable:** Yes

**Example:**
```cpp
struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x % 2 == 0;
    }
};

auto flow1 = flow(executor)
    .transform(AddOne{})
    .filter(IsEven{});
```

---

## reduce()

Parallel reduction to combine multiple values into one.

**Signature:**
```cpp
template<typename ReducerType>
auto reduce(ReducerType reducer)
```

**Fusable:** No

### Built-in reducers (most users)

Andes ships canned reducers for the common cases — no struct boilerplate, no wrapper:

```cpp
#include <andes/operations/lambda_reducer.cuh>

auto flow1 = flow(executor)
    .for_each(GenerateNumbers{})
    .reduce(andes::sum_reducer<int>());
```

The helpers cover the everyday workloads:

| Helper | Identity | Combine | Commit |
|---|---|---|---|
| `andes::sum_reducer<T>()` | `T{0}` | `a + b` | `atomicAdd` |
| `andes::max_reducer<T>()` | `numeric_limits<T>::lowest()` | `max(a, b)` | `atomicMax` |
| `andes::min_reducer<T>()` | `numeric_limits<T>::max()` | `min(a, b)` | `atomicMin` |
| `andes::bitwise_or_reducer<T>()` | `T{0}` | `a \| b` | `atomicOr` |
| `andes::bitwise_and_reducer<T>()` | `~T{0}` | `a & b` | `atomicAnd` |

Supported element types: `int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `float`, `double` for sum; integer types for the bitwise/min/max variants. The two 64-bit variants of `sum_reducer` use the appropriate atomic shape internally (CAS-based on signed 64-bit, where there's no native atomic).

### Custom reducers from three functors (preferred)

If your reduction isn't one of the canned ones but you can write a native atomic commit, hand three captureless functor structs — `identity` + `combine` + `commit` — to `make_reducer`:

```cpp
struct Zero       { __host__ __device__ int  operator()()            const { return 0; } };
struct AddCombine { __host__ __device__ int  operator()(int a, int b) const { return a + b; } };
struct AddCommit  { __device__          void operator()(int* p, int v) const { atomicAdd(p, v); } };

auto flow2 = flow(executor)
    .for_each(GenerateNumbers{})
    .reduce(andes::make_reducer(Zero{}, AddCombine{}, AddCommit{}));   // sum, native atomic
```

`make_reducer` invokes the callables statically (`Fn{}()`), so they must be default-constructible. nvcc's extended `__device__` lambdas are *not* default-constructible even when captureless — use named captureless functor structs, as above.

### Custom reducers from two functors (CAS-loop, slow path)

For combines that don't have a corresponding native atomic intrinsic (e.g. product, custom struct), use the two-functor form. The system synthesizes `commit` as an `atomicCAS` retry loop driven by your `combine`:

```cpp
struct One        { __host__ __device__ float operator()()                   const { return 1.0f; } };
struct MulCombine { __host__ __device__ float operator()(float a, float b)   const { return a * b; } };

auto product = andes::make_reducer(One{}, MulCombine{});
```

⚠ **This is materially slower than the three-lambda form.** The atomicCAS loop serializes committing threads against each other; cost grows linearly with the number of threads targeting the same accumulator (empirically 2-10× the three-lambda form on hot reductions). Use this when correctness is the priority and you can't write a hand-tuned atomic. For sum/min/max/bitwise, prefer the canned helpers above. `T` must be trivially-copyable and 4 or 8 bytes in size (atomicCAS only comes in 32-bit and 64-bit variants).

### Custom reducers as a struct

For more complex reducers (e.g., compound state, non-trivial finalization), implement three `static` methods on a struct. `.reduce()` auto-wraps any bare struct that has `identity` / `combine` / `commit` — you do *not* need to type `ReducerWrapper<>` at the call site. The wrapper does a shared-memory tree reduction across each block, then one atomic commit per block:

```cpp
struct SumOfSquares {
    using value_type = uint64_t;
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

auto flow3 = flow(executor)
    .transform([]__device__(auto& ctx, int x) { return wrap((uint64_t)(x * x)); })
    .reduce(SumOfSquares{});   // auto-wrapped in ReducerWrapper<>
```

The three methods are:

- `identity()` — neutral element (the result for an empty input).
- `combine(a, b)` — non-atomic binary combine; called pairwise during the in-block tree reduction.
- `commit(acc, value)` — atomic write into the destination accumulator. Called once per block with that block's partial reduction.

---

## deterministic_reduce()

Bitwise-stable parallel reduction. Same reducer interface as `.reduce()` (identity / combine / commit), but the result is computed by an ordered fold of per-strand views indexed by `logical_tid`, so it is bitwise-stable across runs regardless of thread scheduling. For *associative* combines this is also a Cilk-style serial-equivalent left fold.

**Signature:**
```cpp
template<typename ReducerType>
auto deterministic_reduce(ReducerType reducer)
```

**Fusable:** No

**When to use:** any reduction where a non-deterministic atomic-commit order would change the result. The motivating cases are non-associative float arithmetic (where `(a+b)+c != a+(b+c)` at the bit level) and any pipeline whose output gets compared bitwise (snapshot tests, hash-of-output regressions, etc.). For associative integer reductions where the only goal is the right *value*, plain `.reduce()` is materially faster.

**Reducer interface** — identical to `.reduce()`: pass any of the canned reducers (`sum_reducer<T>()`, `max_reducer<T>()`, etc.), a `make_reducer(identity, combine, commit)` triple, or a bare struct with the three static methods (auto-wrapped). No code change is needed when swapping a reducer between `.reduce()` and `.deterministic_reduce()`.

**Example — float bitwise stability:**
```cpp
auto pipeline = flow(executor)
    .for_each(GenerateFloats{N})       // produces N floats per leaf
    .deterministic_reduce(andes::sum_reducer<float>());

// Same input → same output bytes, every run.
auto h1 = pipeline.finalize_with_result().submit(0);
executor->launch_tasks();
float v1 = h1.get();
// (re-run …)  float v2 = h2.get();   memcmp(&v1, &v2, 4) == 0
```

**Chain shapes** — supports any chain between the root `FOR_EACH` and `deterministic_reduce` made of `TRANSFORM` / `FILTER` / `CARRY` / `READD` (Phase 1, single-level), plus `RECURSE` / `SUBFLOW` / `DEVICE_SUBFLOW` / `WHILE_LOOP` / nested `FOR_EACH` (Phase 2/3 stride-2 cascade). `FILTER` is supported at any position in the chain (including across fused-group boundaries — e.g. `for_each.filter.recurse.deterministic_reduce`), and the framework's chain-walk cleanup ensures filtered leaves correctly release their slot in the cascade.

**Performance** — Phase 1 (`for_each.deterministic_reduce`) is the fast path. Adding `recurse` / nested `for_each` invokes the stride-2 (or stride-1, when the chain has no `RECURSE`/`SUBFLOW`/`WHILE_LOOP`) cascade.

---

## for_each()

Spawn parallel tasks with dynamic dimensions.

**Signature:**
```cpp
template<typename Func>
auto for_each(Func func)
```

**Returns:** `DIMS<N>(...)` to specify dimensions

**Fusable:** No

**Example:**
```cpp
struct GenerateRange {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const {
        return DIMS<1>(n);  // Spawn n tasks
    }
};

struct ProcessIndex {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(start + coords[0]);
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .transform(ProcessIndex{});
```

**Multi-dimensional:**
```cpp
struct Generate2D {
    template<typename Context>
    __device__ DIMS<2> operator()(Context& ctx, int n) const {
        return DIMS<2>(n, n);  // n×n grid
    }
};
```

---

## aggregate()

Collect multiple values into a ConcurrentVector (created automatically).

**Signature:**
```cpp
template<typename Func>
auto aggregate(Func aggregator)
```

**Fusable:** No

**Example:**
```cpp
struct PassThrough {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct PrintVectorSize {
    template<typename Context, typename Vector>
    __device__ CudaTuple<> operator()(Context& ctx, Vector* vec) const {
        printf("Vector size: %lu\n", vec->get_size());
        return wrap();
    }
};

auto flow1 = flow(executor)
    .transform(PassThrough{})
    .aggregate(PassThrough{})      // Collects into auto-created vector
    .transform(PrintVectorSize{}); // Receives vector pointer
```

---

## deterministic_aggregate()

Collect values into a result vector in a deterministic, slot-ordered layout. Same lambda interface as `.aggregate()` (the functor returns either a scalar element or a `LocalVector<E>*` of elements), but the output is laid out in `logical_tid` order so the resulting vector is bitwise-stable across runs.

**Signature:**
```cpp
template<typename Func>
auto deterministic_aggregate(Func aggregator)
```

**Fusable:** No

**When to use:** any pipeline where the *order* of collected elements matters — output streams that get hashed downstream, snapshot diffs, anything compared bitwise. For unordered collection (just need the set of elements), `.aggregate()` is faster.

**Three internal phases**, selected automatically by chain shape. The user-facing API is identical across them; the distinction is purely a performance characterization.

| Phase | Chain shape | Per-leaf return | Internal layout |
|---|---|---|---|
| 1 (scalar) | single `for_each` → simple ops → `deterministic_aggregate(scalar)` | one element | flat `DetAggregateView` |
| 2 (vec) | single `for_each` → simple ops → `deterministic_aggregate(LocalVector<E>*)` | variable count | flat `DetAggregateView<LeafContrib>` |
| 3 (cascade) | any chain with `RECURSE` / `SUBFLOW` / `WHILE_LOOP` / nested `for_each` | one or variable | tree of `AggNode`s, stride-1 for pure nested `for_each`, stride-2 otherwise |

**Scalar example (Phase 1):**
```cpp
struct EmitTid {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int /*tid*/) const {
        return static_cast<int>(ctx.get_task_id());
    }
};

auto pipeline = flow(executor)
    .for_each([] __device__ (auto&, int) { return DIMS<1>(N); })
    .deterministic_aggregate(EmitTid{})
    .transform(ReadVector{out_buf, &out_size});
// out_buf == [0, 1, 2, …, N-1] bitwise-stable across runs
```

**Variable-count example (Phase 2):**
```cpp
auto pipeline = flow(executor)
    .for_each([] __device__ (auto&, int) { return DIMS<1>(N); })
    .deterministic_aggregate([] __device__ (auto& ctx, int) {
        auto* v = ctx.template get_shared_vector<int>(K);
        int tid = static_cast<int>(ctx.get_task_id());
        for (int k = 0; k < K; ++k) v->push_back(tid + k);
        return v;     // K elements per leaf, all laid out in slot order
    });
```

**Cascading example (Phase 3, recurse + filter):**
```cpp
struct DepthSubtask {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) ctx.subtask(DepthSubtask{}, depth - 1);
        return depth;
    }
};
auto pipeline = flow(executor)
    .for_each([] __device__ (auto&, int) { return DIMS<1>(N); })
    .filter([] __device__ (auto& ctx, int) {
        return (ctx.get_task_id() & 1) == 0;          // keep even tids
    })
    .transform(InjectDepth{D})                          // seed recurse
    .recurse(DepthSubtask{})
    .deterministic_aggregate([] __device__ (auto&, int depth) { return depth; });
```

**Filter** is supported at any position in the chain — including before a non-simple op (`RECURSE`, nested `FOR_EACH`, `SUBFLOW`, `WHILE_LOOP`) that puts `deterministic_aggregate` in a later fused group. The framework's filter cleanup releases the cascade's pending counter for filtered-out leaves so the finalize fires.

**Performance** — Phase 1's lock-free finalize gives near-bandwidth-bound throughput for flat scalar workloads (e.g. 30 G elements/s on Hopper at 1B leaves). Phase 2 amortizes through a single-block prefix scan + multi-block gather. Phase 3 is the heaviest path (per-level `AggMaterializeLevelTask`s); pure nested-`for_each` chains use stride-1 slot layout to halve per-node memory.

---

## aggregate_by_key()

Collect values into a device-side hash table keyed by the first tuple element. Pair it with `set_table_size()` upstream to size the table.

**Signature:**
```cpp
template<typename SizeFunc, uint32_t BlockSize = 1>
auto set_table_size(SizeFunc size_func)

template<typename Func>
auto aggregate_by_key(Func func)
```

**Fusable:** No

**Example:**
```cpp
auto flow1 = flow(executor)
    .for_each(GenerateKVs{})
    .set_table_size([]__device__(auto& ctx, int n) { return n * 2; })  // capacity hint
    .aggregate_by_key([]__device__(auto& ctx, int k, int v) {
        return wrap(k, v);   // (key, value)
    })
    .transform(ReadTable{}); // receives the hash table pointer
```

The size functor runs once at flow-start; its return value sizes the hash table. The aggregator returns `wrap(key, value)` per element; duplicate keys merge per the functor's semantics.

---

## close()

Barrier: waits for every task at this point in the flow to finish, then forwards one thread's args to the next stage. Useful when a downstream operation depends on a side effect that every previous task must have completed (e.g., shared-data mutation followed by a once-only finalization step).

**Signature:**
```cpp
template<uint32_t BlockSize = 1>
auto close()
```

**Fusable:** No

**Example:**
```cpp
auto flow1 = flow(executor)
    .for_each([]__device__(auto& ctx, int n) { return DIMS<1>(n); })
    .transform([]__device__(auto& ctx, int id) {
        update_shared_data(id);
        return wrap(id);
    })
    .close()  // all updates land before the next stage runs
    .transform([]__device__(auto& ctx, int id) {
        finalize_shared_data();  // runs once
        return wrap(id);
    });
```

---

## carry() / readd()

Pair: `carry()` saves a slice of the current tuple into a side channel; `readd()` later retrieves it and appends it to the live args. Use when you need a value to skip past a sequence of stages without polluting every intermediate signature.

**Signatures:**
```cpp
template<typename Func>
auto carry(Func func)            // F returns wrap(carried_tuple, passthrough_tuple)

template<uint32_t BlockSize = 1>
auto readd()                      // appends the carried tuple to the current args
```

**Fusable:** No

**Example:**
```cpp
auto flow1 = flow(executor)
    .carry([]__device__(auto& ctx, int id, float aux) {
        return wrap(wrap(aux),   // carried: float aux
                    wrap(id));   // passthrough: int id
    })
    .transform(WorkOnId{})        // sees only `int id`
    .filter(StillInterested{})    // sees only `int id`
    .readd()                      // (id) → (id, aux)
    .transform(CombineWithAux{}); // sees (int id, float aux)
```

---

## subflow()

Execute another flow asynchronously as a nested operation.

**Signature:**
```cpp
template<typename SubFlowType>
auto subflow(SubFlowType sub)
```

**Fusable:** No

**Example:**
```cpp
auto sub = flow(executor)
    .transform(AddOne{})
    .transform(MultiplyTwo{});

struct CaptureResult {
    int* result_ptr;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

auto parent = flow(executor)
    .subflow(sub)  // Returns future
    .transform(CaptureResult{d_result});

auto finalized = parent.finalize();
finalized.submit(5);          // Input: 5 -> (5+1)*2 = 12
executor->launch_tasks();     // host-blocking; result is now in *d_result
```

---

## while_loop()

Loop until a condition returns false.

**Signature:**
```cpp
template<typename ConditionFunc, typename BodyFlow>
auto while_loop(ConditionFunc condition, BodyFlow body)
```

**Fusable:** No

**Example:**
```cpp
struct Decrement {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 1);
    }
};

struct GreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x > 0;
    }
};

auto loop_body = flow(executor).transform(Decrement{});

auto main_flow = flow(executor)
    .while_loop(GreaterThanZero{}, loop_body);

auto finalized = main_flow.finalize();
finalized.submit(5);          // Loops: 5->4->3->2->1->0
executor->launch_tasks();
```

---

## block<N>()

Set the number of threads per block for the preceding operation.

**Signature:**
```cpp
template<uint32_t BlockSize>
auto block()
```

**Example:**
```cpp
auto flow1 = flow(executor)
    .transform(MyOp{})
    .block<256>();  // 256 threads per block
```

!!! note "Fusion impact"
    Operations with different block sizes do not fuse — they run as separate tasks. If you want a fused `transform → filter → transform` chain to launch as one kernel, give them the same `.block<N>()` (or leave them all at the default).

---

## wave()

Self-relaunching wavefront operation. Each wave runs `func` once per logical task; a `selector` functor then advances the carried arguments and returns the next wave's thread count (`0` terminates). The kernel tail-launches itself via CDP2 — no executor round-trip between waves.

**Signature:**
```cpp
template<typename Func, typename Selector>
auto wave(Func func, Selector selector)
```

**Fusable:** No

**Selector:** a functor `uint32_t operator()(Args&... args)` that mutates the carried args in place and returns the next wave's thread count (`0` stops). Wrap it in `wave_sync(selector)` when the selector must read state the current wave wrote — it then runs on the last block to finish, after a device-wide fence. A plain (light) selector runs at block 0 / thread 0 and lets the runtime batch-issue waves.

**Context methods (`WaveContext`):**

- `ctx.get_task_id()` — logical task index within the wave
- `ctx.get_block_rank()` — thread rank within the cooperative block
- `ctx.get_block_team()` / `ctx.get_tile_team<N>()` — cooperative group handles
- `ctx.allocate(n_bytes)` / `ctx.allocate(n_bytes, team)` — shared memory
- `ctx.kill_task()` — drop this task's continuation

**Example (Game of Life — one wave per generation):**
```cpp
struct WaveBody {                       // runs once per cell, each generation
    GolConfig cfg;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int gen) const {
        if (gen < 0 || gen >= cfg.n_gens) { ctx.kill_task(); return wrap(); }
        uint64_t cell = ctx.get_task_id();
        // ... evolve `cell` for generation `gen`, writing into cfg.grid ...
        ctx.kill_task();
        return wrap();
    }
};
struct WaveSelector {                    // advance gen, return the next wave's width
    uint32_t n_cells; int n_gens;
    __device__ uint32_t operator()(int& gen) const {
        ++gen;
        return (gen < n_gens) ? n_cells : 0u;   // 0 terminates
    }
};

auto life = flow(executor)
    .wave(WaveBody{cfg}, wave_sync(WaveSelector{n_cells, n_gens}))
    .finalize();
life.submit(-1);   // sentinel gen; the selector advances to gen 0 on the first wave
```

---

## frontier()

Double-buffered frontier operation for recursive fan-out patterns. Each round, threads process entries from the current buffer and write new entries into the next buffer via `ctx.spawn()` or `ctx.reserve()`/`ctx.write()`. A controller kernel swaps buffers and relaunches — no executor round-trip, no per-task allocation.

**Signature:**
```cpp
template<typename Func, typename CapacityFunc>
auto frontier(Func func, CapacityFunc capacity_func)
```

**Fusable:** No

The capacity functor receives the same arguments as the main functor and returns a `uint32_t` buffer size.

**Context methods:**

- `ctx.spawn(args...)` — write one entry to the next frontier
- `ctx.reserve(n)` — atomically reserve `n` slots, returns base index
- `ctx.write(idx, args...)` — write entry at a reserved index
- `ctx.get_task_id()` — entry index in the current buffer
- `ctx.get_block_rank()` — thread rank within cooperative block
- `ctx.kill_task()` — prevent continuation into the next flow stage

Entries that do **not** call `ctx.kill_task()` produce continuation tasks that flow into the next operation (e.g., reduce, transform).

**Example (BFS/SSSP):**
```cpp
__device__ GraphCSR d_graph;

struct BFSFrontier {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t start, uint32_t end, uint32_t round) {
        for (uint32_t i = start; i < end; i++) {
            uint32_t neighbor = d_graph.col_indices[i];
            if (atomicCAS(&d_graph.round_found[neighbor], ~0U, round) == ~0U) {
                uint32_t nstart = d_graph.row_offsets[neighbor];
                uint32_t nend = d_graph.row_offsets[neighbor + 1];
                if (nend != nstart) {
                    // Batch-reserve slots, then write per-thread entries
                    uint32_t n = (nend - nstart + GRAIN - 1) / GRAIN;
                    uint32_t base = ctx.reserve(n);
                    for (uint32_t t = 0; t < n; t++) {
                        uint32_t ts = nstart + t * GRAIN;
                        ctx.write(base + t, ts, min(ts + GRAIN, nend), round + 1);
                    }
                }
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

struct BFSCapacity {
    __device__ uint32_t operator()(uint32_t start, uint32_t end, uint32_t round) {
        return (d_graph.n_edges + GRAIN - 1) / GRAIN;
    }
};

auto bfs = flow(executor)
    .frontier(BFSFrontier{}, BFSCapacity{})
    .finalize();
bfs.submit(v0_start, v0_end, 1U);
```

!!! tip "Performance: use `reserve()` + `write()` for batched spawns"
    When spawning multiple children per entry, use `ctx.reserve(n)` to do one atomic operation for all `n` slots, then `ctx.write()` for each. This is significantly faster than calling `ctx.spawn()` in a loop.

!!! tip "Keep frontier entries small"
    Each entry is stored as an `ArgPack` in the buffer. Constant data (e.g., graph pointers) should be stored in `__device__` globals rather than passed per-entry.

---

## multi_wave()

Multi-phase self-relaunching wave for pipeline patterns. Each phase is a separate typed kernel with its own functor and selector. Phases chain via CDP2 tail-launch — no executor round-trip between phases.

**Signature:**
```cpp
template<typename... Phases>
auto multi_wave(Phases... phases)
```

Each phase is created with `wave_phase(functor, selector)`. The selector returns the thread count for its own phase (0 = terminate the chain).

**Fusable:** No

**Selector modes:**

- Light (default): runs at block 0 thread 0. For selectors that return constants.
- Sync (`wave_sync(selector)`): runs on the last block to finish. For selectors that read global state written by the current phase's functor.

**Example (Borůvka MST — 4-phase iteration):**
```cpp
auto mst = flow(executor).multi_wave(
    wave_phase(ResetFunc{},    wave_sync(ResetSize{})),
    wave_phase(FindMinFunc{},  FindMinSize{}),
    wave_phase(MergeFunc{},    MergeSize{}),
    wave_phase(CompressFunc{}, wave_sync(CompressSize{}))
).finalize();
```

Each selector returns its own phase's thread count. `CompressSize` uses `wave_sync` because it reads the `changed` flag written by `MergeFunc`. When it returns 0, the chain terminates. Otherwise it wraps around to phase 0.

**Example (miniWeather — 24-phase timestep):**
```cpp
auto flow_xz = flow(executor).multi_wave(
    wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,0,1,3})),
    wave_phase(WaveFluxX{}, SelFluxX{}),
    wave_phase(WaveTendX{}, SelTend{}),
    wave_phase(WaveApply{}, wave_sync(SelApply{})),
    // ... more sub-steps ...
    wave_phase(WaveNoop{},  wave_sync(SelDone{}))
).finalize();
```

!!! tip "Use `wave_sync` conservatively"
    Only phases whose selectors read global state written by the current phase need `wave_sync`. Phases with constant-returning selectors can use light selectors.

!!! tip "Grid-stride loops"
    The framework automatically uses grid-stride loops when the task count exceeds `max_blocks * blockDim`, capping the grid size for efficient CDP2 launches.

---

## block_range<Min, Max>()

Mark an operation as tunable for the [autotuner](../autotuning.md). At compile time, the block size is resolved from an override macro or defaults to `Min`.

**Signature:**
```cpp
template<uint32_t Min, uint32_t Max>
auto block_range()
```

Both flow-method and op-builder styles work:

```cpp
// Flow method — applies to the preceding operation
auto flow1 = flow(executor)
    .transform(MyOp{}).block_range<1, 256>();

// Op builder — applies to the wrapped operation
auto flow2 = flow(executor)
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>());
```

`Max` is capped at `ExecutorBlockSize` (default 256). A `static_assert` fires if exceeded.

---

## recurse()

Self-referential task submission. The functor runs once per task, may spawn child tasks via `ctx.subtask(Functor{}, args...)`, and then continues down the flow chain. Children inherit the parent's reducer, future, and carry state — so a `recurse → transform → reduce` chain naturally collects results across the whole spawned tree without extra plumbing.

**Signature:**
```cpp
template<typename Func>
auto recurse(Func func)
```

**Fusable:** No

Use `recurse()` for divide-and-conquer patterns whose recursion shape isn't expressible as `while_loop`. For runtime-decided flow *structure* (different operations per branch), use [`device_subflow()`](#device_subflow) instead.

**Example (binary tree expansion):**
```cpp
struct BinaryTreeRecurse {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(BinaryTreeRecurse{}, depth - 1);
            ctx.subtask(BinaryTreeRecurse{}, depth - 1);
        }
        return wrap(depth);
    }
};

auto tree = flow(executor)
    .recurse(BinaryTreeRecurse{})
    .transform(CountOne{})
    .reduce(ReducerWrapper<SumReducer>{});

auto handle = tree.finalize_with_result().submit((uint64_t)3);
executor->launch_tasks();
// handle.get() returns 15 (1 + 2 + 4 + 8 tasks)
```

**Context methods:**

- `ctx.subtask(Functor{}, args...)` — spawn a child task with the given functor and arguments.

The functor passes itself (or any other compatible functor) to `subtask`; each child re-enters the recurse stage. See [`correctness_tests/static_test_lib/recurse_wrapper.cu`](https://github.com/SaltSystemsLab/andes/blob/main/correctness_tests/static_test_lib/recurse_wrapper.cu) for additional patterns (no-op, fixed-fanout, depth-bounded).

---

## device_subflow()

Construct and launch a flow entirely on the device. The functor runs on the GPU, builds a flow, submits it, and returns a `DeviceFuture*`. The next operation receives the unwrapped result.

**Signature:**
```cpp
template<typename F>
auto device_subflow(F func)
```

**Fusable:** No

**Returns:** The functor must return `DeviceFuture<ResultTypes...>*` with an explicit return type (not `auto`).

**Example:**
```cpp
struct SpawnWork {
    template<typename Context>
    __device__ DeviceFuture<int>* operator()(Context& ctx, int x) const {
        auto sub = flow(ctx.executor).transform(AddOne{});
        auto fin = sub.device_finalize();
        auto* future = decltype(fin)::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

auto flow1 = flow(executor)
    .device_subflow(SpawnWork{})
    .transform(UseResult{});  // receives int
```

See [Device Flows](../concepts/device-flows.md) for the full guide.

---

## ctx.get_tile_team<N>()

Sub-block tile of `N` threads partitioned off the block team. There is no
`.tile<N>()` flow modifier — tile width lives at the call site inside the
functor, not in the flow shape. `N` must be a power-of-2 divisor of the
active `block_size`.

**Example:**
```cpp
struct TileSum {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        auto tile = ctx.template get_tile_team<32>();
        int sum = cooperative_groups::reduce(tile, x, cg::plus<int>());
        return wrap(sum);
    }
};

auto flow1 = flow(executor)
    .transform(TileSum{})
    .block<256>();  // run TileSum with 256 threads/block; the functor
                    // partitions that into eight 32-thread tiles
```

---

## finalize()

Prepare flow for execution without result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize();
finalized.submit(42);
executor->launch_tasks();
```

---

## finalize_with_result()

Prepare flow for execution with result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(42);
executor->launch_tasks();

// handle.get() returns the result type directly:
//   1 result  -> T
//   N results -> std::tuple<T1, T2, ...>
//   0 results -> void
int result = handle.get();
// or for multi-result: auto [a, b] = handle.get();

// Distinguish "real result" from "chain was skipped":
if (handle.was_skipped()) { /* upstream filter dropped every task */ }
```

---

## Context types

Each operator's functor receives a `Context&` as its first parameter, but the *concrete type* of that context varies with the operator. The functor's `template<typename Context>` makes this transparent — but knowing which methods are available where helps when you're hunting through autocomplete or compiler errors.

| Operator | Context type | Useful methods |
|---|---|---|
| `transform`, `filter`, `aggregate` | `TaskPathContext` | `get_task_id()`, `get_coords()`, `get_block_rank()`, `get_block_team()`, `template get_tile_team<N>()` |
| `for_each` | `TaskPathContext` | as above, plus the spawn dimensions are reflected in `get_coords()` for downstream stages |
| `recurse` | `TaskPathContext` (with `in_recurse=true`) | as above, plus `ctx.subtask(Functor{}, args...)` to spawn children |
| `wave` | `WaveContext` | `next_wave(DIMS<N>(...), args...)`, `get_task_id()`, `get_block_rank()`, `get_block_team()`, `allocate(...)`, `kill_task()` |
| `frontier` | `FrontierContext` | `spawn(args...)`, `reserve(n)`, `write(idx, args...)`, `get_task_id()`, `get_block_rank()`, `kill_task()` |
| `multi_wave` phase | `WaveContext` (per-phase) | same as `wave`; the selector decides per-phase grid size |
| `device_subflow` | the parent operator's context | call `flow(ctx.executor)` to build a flow on-device; `ctx.round` is the submission round |

### Querying the context family at compile time

The concrete context type (`TaskPathContext<...>`, `WaveContext<...>`, `FrontierContext<...>`) is parameterized by flow-chain details that aren't known when an operator is first attached, so each operator's *holder* struct publishes a `context_tag` alias naming the context *family* instead. Three tag types live in the `andes::` namespace:

| Tag | Operators that use it |
|---|---|
| `andes::task_path_context_tag` | `transform`, `filter`, `reduce`, `for_each`, `aggregate`, `aggregate_by_key`, `recurse`, `device_subflow`, `while_loop` predicate |
| `andes::wave_context_tag` | `wave`, `multi_wave` phases |
| `andes::frontier_context_tag` | `frontier` |

Use them for compile-time dispatch:

```cpp
template<typename Holder>
constexpr bool is_wave_op =
    std::is_same_v<typename Holder::context_tag, andes::wave_context_tag>;
```

For finer-grained capability checks (e.g. "does this context have `next_wave`?"), a SFINAE/concept on the method itself — `decltype(std::declval<Ctx>().next_wave(...))` — is still the right tool.

## Block-size sugar

Three method names show up around block sizing. They all mean roughly the same thing, but the chaining is different:

| Form | Effect |
|---|---|
| `.transform(F{}).block<256>()` | Set block size on the operation you just added. Most common. |
| `.transform(op(F{}).block<256>())` | Configure the operation *before* attaching it. Useful when you want to apply `.block()` / `.block_range()` to a freshly-constructed op without nesting parens awkwardly. |
| `.transform(F{}).block_range<1, 256>()` | Mark the operation as autotunable. The default block size is `Min`; the autotune script sweeps powers of two up to `Max`. See [Autotuning](../autotuning.md). |

Operations with different block sizes do not fuse — pick the same size across a chain of `transform`/`filter` if you want one kernel launch.

## Next Steps

- See [Examples](../examples/index.md) — runnable programs grouped by operator and pattern
- View [Full API Reference](../doxygen/html/index.html) for implementation details
