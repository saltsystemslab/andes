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

### Custom reducers from three lambdas (preferred)

If your reduction isn't one of the canned ones but you can write a native atomic commit, hand `identity` + `combine` + `commit` to `make_reducer`:

```cpp
auto flow2 = flow(executor)
    .for_each(GenerateNumbers{})
    .reduce(andes::make_reducer(
        []__host__ __device__()              { return 0; },
        []__host__ __device__(int a, int b)  { return a + b; },     // sum
        []__device__         (int* p, int v) { atomicAdd(p, v); }   // native atomic
    ));
```

All three callables must be captureless (default-constructible).

### Custom reducers from two lambdas (CAS-loop, slow path)

For combines that don't have a corresponding native atomic intrinsic (e.g. product, custom struct), use the two-lambda form. The system synthesizes `commit` as an `atomicCAS` retry loop driven by your `combine`:

```cpp
auto product = andes::make_reducer(
    []__host__ __device__()                  { return 1.0f; },
    []__host__ __device__(float a, float b)  { return a * b; });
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
        printf("Vector size: %lu\n", vec->size());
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

## pipeline()

Run several pre-built flows (**stages**) in sequence and iterate the whole
sequence until a device predicate says stop — the entire loop runs on the GPU
under a **single** `launch_tasks()`, with no per-iteration host↔device sync. It
is sugar over `while_loop` + `subflow`, so it inherits their semantics.

Include: `<andes/core/pipeline.cuh>` (also pulled in by `<andes/andes.cuh>`).

**Signature:**
```cpp
template<typename ExecutorType>
auto pipeline(ExecutorType* exec);          // then .stage(flow)... .until(pred)

// on the builder:
auto stage(StageFlow flow) const;           // append a stage (State -> State)
auto until(Pred device_predicate) const;    // returns a FinalizedFlowWithResult
```

**Fusable:** No

**Contract:** each stage is net **type-preserving** (takes the carried value,
returns the same type) — stages typically thread a shared-device-state handle
they mutate in place. `until(pred)` is a device predicate `(ctx, carried...) ->
bool` that returns **true when the pipeline should stop**. `.run(seed)` seeds the
first iteration and returns the final carried value.

**Example:**
```cpp
auto stage1 = flow(exec).transform(AddOne{});    // x -> x+1
auto stage2 = flow(exec).transform(TimesTwo{});  // x -> x*2

int result = andes::pipeline(exec)
    .stage(stage1)
    .stage(stage2)
    .until(Converged{})        // stop once x >= 100
    .run(0);                   // 0->2->6->14->30->62->126, device-resident
```

Prefer `pipeline` over a host loop that re-submits flows per iteration — that
pattern costs a host↔device sync every stage every iteration (see
[Performance Cost Model](../concepts/performance-cost-model.md)).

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

Self-relaunching wavefront operation. The functor runs once per logical task each
wave; a **selector** then chooses the next wave's thread count and may advance the
carried arguments. The kernel tail-launches itself via CDP2 — no executor
round-trip between waves.

**Signature:**
```cpp
template<typename Func, typename Selector>
auto wave(Func func, Selector selector)
```

**Fusable:** No

The **functor** processes one logical task per call — indexed by `ctx.get_task_id()`
— against the wave's carried arguments. The **selector** receives those carried
arguments *by mutable reference*, advances them for the next wave, and returns the
next wave's thread count. Return `0` to terminate.

- A plain selector runs on block 0, thread 0 — use it when the next size is a
  constant or a simple function of the carried args.
- `wave_sync(selector)` runs the selector on the **last block to finish**, so it can
  read global state that the current wave's functor just wrote.

**Context methods:**

- `ctx.get_task_id()` — logical task index within the wave
- `ctx.get_block_rank()` — thread rank within a cooperative block (with `.block<N>()`)
- `ctx.get_block_team()` / `ctx.get_tile_team<N>()` — cooperative group handles
- `ctx.allocate(n_bytes)` — shared-memory scratch
- `ctx.kill_task()` — prevent a continuation task into the next flow stage

**Example (Conway's Game of Life — one wave per generation):**
```cpp
struct WaveBody {                        // runs once per cell, each wave
    GolConfig cfg;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int gen) const {
        uint64_t pid = ctx.get_task_id();
        if (gen >= 0 && pid < (uint64_t)cfg.W * cfg.H) {
            // ... evolve cell `pid` for generation `gen` ...
        }
        ctx.kill_task();                 // no downstream continuation
        return wrap();
    }
};

struct WaveSelector {                    // returns the NEXT wave's thread count
    uint32_t n_cells;
    int n_gens;
    __device__ uint32_t operator()(int& gen) const {   // carried args, by ref
        ++gen;                           // advance state for the next wave
        return (gen < n_gens) ? n_cells : 0u;          // 0 => terminate
    }
};

flow(executor)
    .wave(WaveBody{cfg}, wave_sync(WaveSelector{n_cells, n_gens}))
    .finalize()
    .submit(-1);                         // gen starts at -1; first wave is a warm-up
```

See `examples/game_of_life.cu` and `examples/mandelbrot_zoom_wave.cu` for complete
runnable versions.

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

!!! warning "Getting a result from a frontier"
    A frontier processes a *set* of entries, not a single value stream, so a **bare
    terminal** frontier owns no result future. To return a value, follow the frontier
    with a terminal operation that owns the future — **`.close()`, `.reduce()`, or
    `.filter()`**. For a pure side-effecting frontier, end the chain with `finalize()`
    (no result) and read results via `ctx.write` / a `__device__` global. (Under
    `ANDES_DEBUG` the bare-terminal case traps with a clear message instead of hanging.)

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

## Monadic operators: wrap_in / unwrap_present / unwrap_or

An optional-typed ("Maybe") chain. `wrap_in<M>()` lifts each value into a monad `M`,
after which ordinary `transform`/`filter` steps are implicitly lifted over it;
`unwrap_present()` / `unwrap_or()` exit the chain.

**Signatures:**
```cpp
template<template<typename> class M> auto wrap_in();     // enter: value -> M<value> via M::pure()
auto unwrap_present();                                    // exit: drop empties, unwrap present
template<typename D> auto unwrap_or(D default_value);     // exit: empty -> default, keep count
```

- `wrap_in<andes::Maybe>()` — enter the chain; subsequent `transform`/`filter` are
  applied through the monad (an empty stays empty).
- `unwrap_present()` — `Flow<Maybe<T>>` becomes `Flow<T>`, **filtering out** empties.
- `unwrap_or(d)` — `Flow<Maybe<T>>` becomes `Flow<T>`, replacing empties with `d` and
  preserving the element count.

**Fusable:** Yes — the has-value check inlines with adjacent transform/filter steps.

```cpp
flow(exec)
    .for_each(SpawnN{})
    .wrap_in<andes::Maybe>()               // enter Maybe
    .transform(op(MaybeReciprocal{}))      // lifted: propagates empties
    .unwrap_or(0)                          // exit: empty -> 0
    .reduce(sum_reducer<int>())
    .finalize_with_result();
```

---

## saturate<W>() / saturate_range<Min, Max>()

Automatic recurse **coarsening** — attach directly after `recurse()`. Once the live
recurse frontier (the number of concurrent recursive tasks in a round) reaches width
`W`, `ctx.subtask` stops spawning and folds each child's subtree inline on one thread
via the recursion's detected reducer. Your `recurse` functor is unchanged — you write
no serial base case. `W` tracks *machine width*, not problem size, so one value carries
across all input sizes.

**Signatures:**
```cpp
template<uint32_t W> auto saturate();                        // pin the width
template<uint32_t Min, uint32_t Max> auto saturate_range();  // make W tunable [Min,Max]
```

`saturate_range<Min,Max>()` marks `W` tunable, so `.submit_autotune()` sweeps it as a
second axis alongside block size. Only meaningful on a `recurse` stage.

```cpp
flow(exec)
    .recurse(Fib{})
    .saturate<2048>()        // coarsen once 2048 recursive tasks are live
    .reduce(sum_reducer<uint64_t>())
    .finalize_with_result();
```

See also [Autotuning](../autotuning.md).

---

## tune_fusion()

Ties this op's block size to the most recent preceding tunable (`block_range<>()`)
holder during a `.submit_autotune()` sweep, so adjacent fusable ops keep a shared block
size and fusion isn't broken by independent sweeps. Equivalent to a plain
`.transform(...)` when autotune is off. Conflicts with a `.block_range<>()` on the same
op — a `static_assert` fires. Detailed in [Autotuning](../autotuning.md).

---

## smem<N>()

Terminal modifier declaring a flow's per-launch **dynamic** shared-memory size for the
typed fast-path kernels. Call it after all operators, right before `.finalize()`.
`.smem<0>()` launches with zero dynamic smem to recover full CDP occupancy on Hopper;
`.smem<N>()` sizes both the launch reservation and the `ctx.allocate()` capacity to
exactly `N`. Opt-in — flows without it keep the executor's default `smem_bytes`.

```cpp
flow(exec).for_each(Spawn{}).transform(op(Body{}).block<256>())
          .close<256>().smem<0>().finalize().submit(n);
```

Full mechanism, gotchas, and the latency-vs-ALU caveat are in
[Occupancy & Shared Memory](../concepts/occupancy.md).

---

## load()

Device-thread-driven host→device load that produces a result future — no host round-trip.
`load_object` / `load_buffer` (in `<andes/operations/load.cuh>`, pulled in by
`<andes/andes.cuh>`) copy data from device-accessible host memory (pinned+mapped via
`cudaHostAlloc`+`cudaHostGetDevicePointer`, or managed memory) into device memory using
Andes tasks; downstream flows tie to the load by taking its future as a `submit()`
argument. Andes defers the dependents on-device until the load resolves.

```cpp
auto loaded = andes::load_buffer(exec, mapped_src, n);   // LoadedBuffer<T>
flow(exec).transform(use_buf).finalize().submit(loaded.future);
exec->launch_tasks();            // load + dependents drain together
// keep `loaded` alive until after launch_tasks() — it frees the buffer on destruction.
```

!!! note "Sizing the executor for load_buffer"
    `load_buffer` spawns one `for_each` group of `num_tasks * BLK` threads, so the
    executor must be built with `max_threads_per_task` ≥ that product (use `1u << 31`
    for safety).

!!! note "Include path"
    The `load_*` helpers live in `<andes/operations/load.cuh>`; `#include <andes/andes.cuh>`
    pulls them in, a bare `#include <andes/core/flow.cuh>` does not.

---

## for_each modifiers: may_be_empty() / may_smem_alloc()

Wrap a `for_each` functor in `for_each_builder(...)` to opt into two behaviors:

```cpp
.for_each(for_each_builder(GenN{}).may_be_empty())     // this for_each may spawn 0 tasks
.for_each(for_each_builder(GenN{}).may_smem_alloc())   // its body calls ctx.allocate()
```

- `may_be_empty()` — permits a `for_each` that expands to `DIMS<1>(0)` (spawns nothing);
  without it, an empty expansion is treated as a misuse. Needed e.g. before a
  `deterministic_reduce` that must still resolve on empty input.
- `may_smem_alloc()` — opt out of the inline "Group 0" fast path for a `for_each` whose
  body calls `ctx.allocate()`, so the executor provisions shared memory for it.

---

## wave_static()

A selector wrapper (sibling of `wave_sync`) for `wave()`. Wrap the selector in
`wave_static(...)` when the next wave's size does **not** depend on state the current
wave just wrote — Andes can then pre-evaluate it and batch several CDP2 tail-launches
together, cutting per-wave launch overhead. Use plain (block-0) selectors for simple
constants, `wave_sync(...)` when the size reads freshly-written global state, and
`wave_static(...)` when the size is independent of the wave's output.

---

## Point-free pipe API (andes::ops)

Every stage operator has a free-function form in `andes::ops` that composes with
`operator|`, as an alternative to method chaining:

```cpp
using namespace andes;
auto f = flow(exec)
    | ops::for_each(SpawnN{})
    | ops::transform(op(Body{}))
    | ops::filter(Keep{})
    | ops::reduce(sum_reducer<int>());
auto handle = f.finalize_with_result().submit(n);
```

The builders — `ops::transform`, `ops::filter`, `ops::reduce`, `ops::for_each`,
`ops::aggregate`, `ops::aggregate_by_key`, `ops::carry`, `ops::readd`, `ops::close`,
`ops::subflow`, `ops::device_subflow`, `ops::recurse`, `ops::wave`, `ops::frontier`,
`ops::while_loop` — live in the nested `andes::ops` namespace (**not** `andes`), so a
`using namespace andes;` does not inject common identifiers like `close`/`filter`
into your scope. Each is a drop-in for the corresponding method: `| ops::transform(x)`
≡ `.transform(x)`.

---

## Context types

Each operator's functor receives a `Context&` as its first parameter, but the *concrete type* of that context varies with the operator. The functor's `template<typename Context>` makes this transparent — but knowing which methods are available where helps when you're hunting through autocomplete or compiler errors.

| Operator | Context type | Useful methods |
|---|---|---|
| `transform`, `filter`, `aggregate` | `TaskPathContext` | `get_task_id()`, `get_coords()`, `get_block_rank()`, `get_block_team()`, `template get_tile_team<N>()` |
| `for_each` | `TaskPathContext` | as above, plus the spawn dimensions are reflected in `get_coords()` for downstream stages |
| `recurse` | `TaskPathContext` (with `in_recurse=true`) | as above, plus `ctx.subtask(Functor{}, args...)` to spawn children |
| `wave` | `WaveContext` | `get_task_id()`, `get_block_rank()`, `get_block_team()`, `template get_tile_team<N>()`, `allocate(...)`, `kill_task()` — the next wave's size comes from the *selector* argument, not a context call |
| `frontier` | `FrontierContext` | `spawn(args...)`, `reserve(n)`, `write(idx, args...)`, `get_task_id()`, `get_block_rank()`, `kill_task()` |
| `device_subflow` | the parent operator's context | call `flow(ctx.executor)` to build a flow on-device; `ctx.round` is the submission round |

### Querying the context family at compile time

The concrete context type (`TaskPathContext<...>`, `WaveContext<...>`, `FrontierContext<...>`) is parameterized by flow-chain details that aren't known when an operator is first attached, so each operator's *holder* struct publishes a `context_tag` alias naming the context *family* instead. Three tag types live in the `andes::` namespace:

| Tag | Operators that use it |
|---|---|
| `andes::task_path_context_tag` | `transform`, `filter`, `reduce`, `for_each`, `aggregate`, `aggregate_by_key`, `recurse`, `device_subflow`, `while_loop` predicate |
| `andes::wave_context_tag` | `wave` |
| `andes::frontier_context_tag` | `frontier` |

Use them for compile-time dispatch:

```cpp
template<typename Holder>
constexpr bool is_wave_op =
    std::is_same_v<typename Holder::context_tag, andes::wave_context_tag>;
```

For finer-grained capability checks (e.g. "does this context have `spawn`?"), a SFINAE/concept on the method itself — `decltype(std::declval<Ctx>().spawn(...))` — is still the right tool.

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
