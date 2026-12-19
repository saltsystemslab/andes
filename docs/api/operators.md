# Flow Operators

Reference for the flow operators in Andes.

The examples assume a runtime and the umbrella header:

```cpp
#include <andes/andes.cuh>
using namespace andes;

andes::runtime rt;          // executor + device allocator
// auto* executor = rt.executor();   // if an Executor* is needed explicitly
```

`flow(rt)` starts a flow on the runtime's executor and `rt.launch_tasks()` runs everything submitted so far. `flow(rt.executor())` is equivalent.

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

auto flow1 = flow(rt).transform(AddOne{});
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

auto flow1 = flow(rt)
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

auto flow1 = flow(rt)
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

auto flow2 = flow(rt)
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

auto flow3 = flow(rt)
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
auto pipeline = flow(rt)
    .for_each(GenerateFloats{N})       // produces N floats per leaf
    .deterministic_reduce(andes::sum_reducer<float>());

// Same input → same output bytes, every run.
auto h1 = pipeline.finalize_with_result().submit(0);
rt.launch_tasks();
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

auto flow1 = flow(rt)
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
        printf("Vector size: %lu\n", (unsigned long)vec->size());
        return wrap();
    }
};

auto flow1 = flow(rt)
    .transform(PassThrough{})
    .aggregate(PassThrough{})      // Collects into auto-created vector
    .transform(PrintVectorSize{}); // Receives vector pointer
```


### ConcurrentVector

`andes::ConcurrentVector<T, min_items = 64, max_items = 2^26, Published = false>`
(`include/andes/utils/concurrent_vector.cuh`) is the lock-free device vector
behind `.aggregate()`; it can also be used directly in functors.

| Call | Meaning |
|---|---|
| `init()` | Initialize (one thread); allocates the first level. |
| `push_back(x)` | Append from any thread; returns the slot. Lanes of a warp that push to the same vector reserve their slots with one atomic. |
| `reserve(n)` | Allocate every level needed for `n` items up front (one thread), so appends never allocate. |
| `size()`, `operator[](i)` | Number of reserved slots and element access. Safe once all appends have finished (e.g. in a later stage): while appends are running, a reserved slot may not be written yet. |
| `release()` | Free the backing storage. |

Storage grows in levels that double in size; reaching the middle of a level
allocates the next one ahead of time.

**Reading while others append.** Instantiate with `Published = true` and append
with `push_back_published(x)`. Every slot below `published_size()` is written
and visible, so readers can scan safely while appends continue:

```cpp
using Pool = andes::ConcurrentVector<Clause, 64, (1ull << 26), /*Published=*/true>;

__device__ void share(Pool* pool, const Clause& c) { pool->push_back_published(c); }

// Scan clauses published since `cursor`; returns the new cursor to resume from.
__device__ uint64_t scan(Pool* pool, uint64_t cursor) {
    return pool->for_each_published(cursor, [&](uint64_t i, const Clause& c) { /* use c */ });
}
```

`try_read(i, out)` reads one slot if it is published. Publication follows
reservation order per warp group, so `push_back_published` costs more than
`push_back` under heavy contention; vectors with `Published = false` (the default,
used by `.aggregate()`) do not pay it.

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

auto pipeline = flow(rt)
    .for_each([] __device__ (auto&, int) { return DIMS<1>(N); })
    .deterministic_aggregate(EmitTid{})
    .transform(ReadVector{out_buf, &out_size});
// out_buf == [0, 1, 2, …, N-1] bitwise-stable across runs
```

**Variable-count example (Phase 2):**
```cpp
auto pipeline = flow(rt)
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
auto pipeline = flow(rt)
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

Group values by key into a device-side hash table. Every value is kept: the table maps each distinct key to a `ConcurrentVector` that holds all values emitted with that key, in no particular order. For a per-key reduction (one value per key), use [`reduce_by_key()`](#reduce_by_key) instead.

**Signature:**
```cpp
template<typename SizeFunc, uint32_t BlockSize = 1>
auto set_table_size(SizeFunc size_func)     // size_func(ctx, args...) -> DIMS<1>(initial capacity)

template<typename Func>
auto aggregate_by_key(Func func)            // func(ctx, args...) -> wrap(key, value)
```

**Fusable:** No

`set_table_size()` must come before the stage that produces the pairs. Its functor runs once and returns the initial table capacity; the table grows automatically when its load factor passes 75 %, so the value is a hint, not a limit. The stage after `aggregate_by_key()` receives one task with a pointer to the table (`AggregateHashTable<Key, Value>*`). To visit the groups, spawn one task per slot and skip empty slots:

```cpp
struct SetCapacity  { template<typename Ctx> __device__ DIMS<1> operator()(Ctx&) const { return DIMS<1>(1024); } };
struct SpawnN       { template<typename Ctx> __device__ DIMS<1> operator()(Ctx&) const { return DIMS<1>(100000); } };
struct KeyMod16     { template<typename Ctx> __device__ CudaTuple<int, int> operator()(Ctx& ctx) const {
                          return wrap((int)(ctx.get_task_id() % 16), 1); } };
struct SpawnSlots   { template<typename Ctx, typename T> __device__ DIMS<1> operator()(Ctx&, T* t) const { return DIMS<1>(t->capacity); } };
struct TagSlot      { template<typename Ctx, typename T> __device__ CudaTuple<T*, uint32_t> operator()(Ctx& ctx, T* t) const {
                          return wrap(t, (uint32_t)ctx.get_task_id()); } };
struct IsFilled     { template<typename Ctx, typename T> __device__ bool operator()(Ctx&, T* t, uint32_t i) const { return t->is_index_filled(i); } };
struct GroupSize    { template<typename Ctx, typename T> __device__ CudaTuple<uint32_t> operator()(Ctx&, T* t, uint32_t i) const {
                          auto kv = t->get_by_index(i);           // (key, ConcurrentVector<Value>*)
                          return wrap((uint32_t)kv.template get<1>()->size()); } };

auto f = flow(rt)
    .set_table_size(SetCapacity{})
    .for_each(SpawnN{})
    .aggregate_by_key(KeyMod16{})       // 16 groups of 6250 values each
    .for_each(SpawnSlots{})
    .transform(TagSlot{})
    .filter(IsFilled{})
    .transform(GroupSize{})
    .reduce(sum_reducer<uint32_t>());   // total values = 100000
```

---

## scan()

Exclusive prefix scan over the logical tasks of the enclosing `for_each`.

**Signature:**
```cpp
template<typename Reducer>
auto scan(Reducer reducer)
```

**Fusable:** Yes (within its group)

The stage before `.scan()` produces one value per task. The stages after it receive `(exclusive_prefix, value)`, where the prefix combines the values of all tasks with a smaller logical index. An inclusive scan is `combine(exclusive_prefix, value)`. `scan` accepts the same reducers as `.reduce()` and uses only `identity` and `combine`. Filtered-out tasks contribute the identity and skip the downstream stages. The scan runs as one single-pass kernel (decoupled look-back).

Current restriction: block size 1. A `.close()` is optional: see [Chaining group primitives](#chaining-group-primitives).

```cpp
uint32_t* in  = ...;   // device arrays of n elements
uint32_t* out = ...;

auto f = flow(rt)
    .for_each([] __device__ (auto&, int n) { return DIMS<1>(n); })
    .transform([=] __device__ (auto& ctx, int) { return in[ctx.get_task_id()]; })
    .scan(sum_reducer<uint32_t>())
    .transform([=] __device__ (auto& ctx, uint32_t excl, uint32_t) {
        out[ctx.get_task_id()] = excl;
        return wrap();
    })
    .close()
    .finalize();
f.submit(n);
rt.launch_tasks();
```

---

## sort()

Stable ascending sort of the logical tasks of the enclosing `for_each` by a 32- or 64-bit key.

**Signature:**
```cpp
auto sort()
```

**Fusable:** Yes (within its group)

The stage before `.sort()` returns a key or a `(key, value)` pair whose value is a 4-byte trivially copyable type. Keys are 32-bit (`unsigned int`, `int`, `float`) or 64-bit (`uint64_t`, `int64_t`, `double`); the key type is taken from that stage's return type. 64-bit keys take 8 radix passes instead of 4 (and skip the single-grid fused path), so they cost roughly twice as much. The stages after it run once per surviving task with `(sorted_position, key)` or `(sorted_position, key, value)`; `sorted_position` is a `uint64_t`, and `ctx.get_task_id()` there also returns the sorted position. Equal keys keep their logical-task order, and filtered-out tasks are dropped. The implementation is an LSD radix sort with 8-bit digits; inputs that fit one tile sort in a single kernel.

Current restriction: block size 1. A `.close()` after the stages that follow it is optional: see [Chaining group primitives](#chaining-group-primitives).

```cpp
const float* in  = ...;
float*       out = ...;

auto f = flow(rt)
    .for_each([] __device__ (auto&, int n) { return DIMS<1>(n); })
    .transform([=] __device__ (auto& ctx, int) { return in[ctx.get_task_id()]; })
    .sort()
    .transform([=] __device__ (auto&, uint64_t pos, float key) { out[pos] = key; return wrap(); })
    .close()
    .finalize();
```

### sort(key_fn), andes::desc, andes::by

`.sort(key_fn)` is `.transform(key_fn).sort()`: `key_fn(ctx, args...)` returns a key or `wrap(key, value)`, and runs fused into the sort's first pass, so it costs nothing over a plain `.sort()`. Two key wrappers express the usual orders as radix keys:

- `andes::desc(k)` sorts descending (its radix bits are inverted). The stages after the sort receive a `desc_key<K>`, which converts to `K`.
- `andes::by(a, b)` sorts by `a`, then `b`, for two 32-bit keys (either can be a `desc(...)`). It packs them into one 64-bit key, so it costs a 64-bit sort. The stages after receive a `by_key<A, B>` with `.first` and `.second`.

```cpp
// distinct ids by count, most common first, ties by id
.sort([] __device__ (auto&, uint32_t id, uint32_t count) { return by(desc(count), id); })
.transform([=] __device__ (auto&, uint64_t pos, by_key<desc_key<uint32_t>, uint32_t> k) { out[pos] = k.second; return wrap(); })
```

---

## top_k()

The first `k` items in an order you give; `k` is a run-time value.

**Signature:**
```cpp
template<typename Cmp> auto top_k(uint64_t k, Cmp less)
auto top_k(uint64_t k)
```

`less(a, b)` returns true when item `a` comes before item `b` (a strict weak order). The items reach the stages after `.top_k()` unchanged, for the first `min(k, n)` of them in that order, and `ctx.get_task_id()` there is the item's rank. A one-value item is passed to `less` as itself. An item of several values (`wrap(id, count)`) is passed as a `CudaTuple`, which unpacks with a structured binding (`auto [id, count] = a;`) or `a.template get<0>()`. Ties keep logical-task order.

`.top_k(k)` without a comparator orders by a radix key instead, like `.sort()`: the item is a key or `(key, value)`, smallest key first (`andes::desc(key)` for largest), handed on unchanged in the same way. Use it when the order is a key: it is a radix sort, while the comparator form is a merge sort (see `sort_comparator()`). Both sort every item first in v1.

```cpp
// the 3 most common ids
.reduce_by_key(sum_reducer<uint32_t>())                    // (id, count) per distinct id
.top_k(3, [] __device__ (auto a, auto b) {
    auto [ida, ca] = a; auto [idb, cb] = b;
    return ca > cb;                                         // larger count first
})
.transform([=] __device__ (auto& ctx, uint32_t id, uint32_t count) { top[ctx.get_task_id()] = id; return wrap(); })
.finalize();
```

---

## sort_comparator()

Stable sort with a comparator, for orders a radix key cannot express.

**Signature:**
```cpp
template<typename Cmp> auto sort_comparator(Cmp less)
```

The stage before it produces the element: one value, or several with `wrap(...)`. `less(a, b)` must be a strict weak order. It receives the values themselves for a one-value element, or two `CudaTuple`s (`a.template get<0>()`, ...) otherwise. The stages after it run once per element with `(sorted_position, element values...)`. Equal elements keep logical-task order, and filtered-out tasks are dropped. Elements are trivially copyable, up to 56 bytes.

It is a merge sort (a shared-memory block sort, then one merge pass per doubling of the run length), O(n log n) comparisons: several times slower than `.sort()`. Prefer `.sort(key_fn)` with `desc` / `by` when a key exists.

```cpp
struct ByLengthThenName {   // elements: (length, name hash, index)
    template <class T> __device__ bool operator()(const T& a, const T& b) const {
        if (a.template get<0>() != b.template get<0>()) return a.template get<0>() < b.template get<0>();
        return a.template get<1>() < b.template get<1>();
    }
};
.sort_comparator(ByLengthThenName{})
.transform([=] __device__ (auto&, uint64_t pos, uint32_t len, uint32_t name, uint32_t i) { order[pos] = i; return wrap(); })
```

---

## Chaining group primitives

`.scan()`, `.sort()`, `.top_k()`, `.sort_comparator()` and `.reduce_by_key()` each run as one kernel family over the logical tasks of the enclosing `for_each`, and the transforms / filters after them run once per output element. What comes next is handled by the builder:

- **`.finalize()` / `.finalize_with_result()`** with the group still open appends the `.close()` for you.
- **Any other operator** (another primitive, `.reduce()`, `.for_each()`) splits the group: the elements reaching that point are written to a buffer in output order (sorted position, dense key index or logical index), the group closes, and a new fan-out over the buffer feeds the operator. It sees exactly the element stream it would have seen inline.

```cpp
// the 3 most common ids, in one flow: count, then rank by count
auto f = flow(rt)
    .for_each([] __device__ (auto&, int n) { return DIMS<1>(n); })
    .transform([=] __device__ (auto& ctx, int) { return wrap(ids[ctx.get_task_id()], 1u); })
    .reduce_by_key(sum_reducer<uint32_t>())
    .top_k(3, [] __device__ (auto a, auto b) { return a.template get<1>() > b.template get<1>(); })   // by count
    .transform([=] __device__ (auto& ctx, uint32_t id, uint32_t count) { top[ctx.get_task_id()] = id; return wrap(); })
    .finalize();
```

The buffer holds one slot per logical task of the first group (element plus an 8-byte tag), is allocated before that group's kernel launches, and is freed at the start of the next `launch_tasks()`.

---

## reduce_by_key()

Reduce values with equal keys over the logical tasks of the enclosing `for_each`.

**Signature:**
```cpp
template<typename Reducer>
auto reduce_by_key(Reducer reducer)
```

**Fusable:** Yes (within its group)

The stage before `.reduce_by_key()` returns a `(key, value)` pair per task, with a 32-bit key (`unsigned int`, `int` or `float`, compared by bit pattern). Values with the same key are folded with the reducer (any reducer accepted by `.reduce()`). The stages after it run once per distinct key with `(key, reduced_value)`; `ctx.get_task_id()` there is a dense index in `[0, number of distinct keys)`, in unspecified order. Filtered-out tasks contribute nothing. The implementation is a hash aggregation with per-block shared-memory pre-aggregation.

Current restriction: block size 1. A `.close()` is optional: see [Chaining group primitives](#chaining-group-primitives).

```cpp
const uint32_t* keys = ...;  const float* vals = ...;
uint32_t* out_keys = ...;    float* out_sums = ...;

auto f = flow(rt)
    .for_each([] __device__ (auto&, int n) { return DIMS<1>(n); })
    .transform([=] __device__ (auto& ctx, int) {
        const uint64_t i = ctx.get_task_id();
        return wrap(keys[i], vals[i]);
    })
    .reduce_by_key(sum_reducer<float>())
    .transform([=] __device__ (auto& ctx, uint32_t key, float sum) {
        out_keys[ctx.get_task_id()] = key;
        out_sums[ctx.get_task_id()] = sum;
        return wrap();
    })
    .close()
    .finalize();
```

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
auto flow1 = flow(rt)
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
auto flow1 = flow(rt)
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
auto sub = flow(rt)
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

auto parent = flow(rt)
    .subflow(sub)  // Returns future
    .transform(CaptureResult{d_result});

auto finalized = parent.finalize();
finalized.submit(5);          // Input: 5 -> (5+1)*2 = 12
rt.launch_tasks();     // host-blocking; result is now in *d_result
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

auto loop_body = flow(rt).transform(Decrement{});

auto main_flow = flow(rt)
    .while_loop(GreaterThanZero{}, loop_body);

auto finalized = main_flow.finalize();
finalized.submit(5);          // Loops: 5->4->3->2->1->0
rt.launch_tasks();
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
auto flow1 = flow(rt)
    .transform(MyOp{})
    .block<256>();  // 256 threads per block
```

!!! note "Fusion impact"
    Operations with different block sizes do not fuse — they run as separate tasks. If you want a fused `transform → filter → transform` chain to launch as one kernel, give them the same `.block<N>()` (or leave them all at the default).

---

## no_fuse()

Run the preceding `transform` or `filter` as its own task. It doesn't fuse with the op after it, and it doesn't join the group before it.

**Signature:**
```cpp
auto no_fuse()
```

**Example:**
```cpp
// Without no_fuse: one fused task [A B C].
// With it: [A] [B] [C]. Each is its own task, so a task's B runs in a
// later kernel launch than its A (and C later than B).
auto f = flow(rt)
    .for_each(Spawn{})
    .transform(A{})
    .transform(B{}).no_fuse()
    .transform(C{})
    .reduce(andes::sum_reducer<int64_t>());
```

Use it to keep a heavy or divergent stage out of a fused kernel, or to separate a stage that writes shared memory from the stage that reads it.

!!! warning "Not a global barrier"
    `no_fuse()` orders each task's stages, but a fan-out large enough to span several rounds can have some A's still running while other tasks' B's start. If a stage must see **every** write of the previous stage (for example, neighbour cells in a grid), put the stages in two flows with a `launch_tasks()` between them.

- Applies to `transform` and `filter` only. Any other op is already a task boundary, and using it there is a `static_assert`.
- It composes with `.block<N>()` / `.block_range<>()` / `.saturate()` in either order. Calling it twice is the same as calling it once.
- Each extra task costs one queue round trip, so use it only where the ordering matters.

---

## wave()

Iterate a kernel on the device without returning to the executor. `wave` has three forms; [Wave & Frontier](../concepts/wave-frontier.md) describes their semantics in full.

**Signatures:**
```cpp
template<typename F, typename S>
auto wave(F func, S selector);                              // one function

template<typename F0, typename S0, typename F1, typename S1, typename... Rest>
auto wave(F0 a, S0 a_sel, F1 b, S1 b_sel, Rest... rest);    // fixed cycle A, B, ...

auto wave(WavePhases<Fs...> phases, Schedule schedule);     // phases = wave_phases(F0, F1, ...)
```

**Fusable:** No

- `func(ctx, args...)` runs once per logical task of a wave; its return value is ignored. `ctx` is a `WaveContext`.
- A selector `uint32_t operator()(Args&... args)` receives the carried arguments by reference, may modify them, and returns the next task count (`0` ends the wave).
- A schedule `andes::WaveStep operator()(Args&... args)` returns `WaveStep{fn, n}`: the index of the next function and its task count.
- Wrap a selector or schedule in `wave_sync(...)` when it reads global state the previous wave wrote. Otherwise it is evaluated ahead of time for batches of up to 32 waves. `wave_static(...)` marks a selector as data-independent explicitly.
- In the single-function form the first wave runs at the launching task's width; in the multi-function forms the first phase's count comes from its selector or the schedule.
- Each wave starts after the previous one has completed. When the wave ends, the next operator receives one task with the final carried arguments.

**Context methods (`WaveContext`):** `get_task_id()`, `get_block_rank()`, `get_block_team()`, `get_tile_team<N>()`, `allocate(n_bytes)`.

**Example (one wave per generation):**
```cpp
struct Step {
    float* grid;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int gen, int n_gens) const {
        if (gen < 0) return wrap();                 // first wave runs at width 1: skip
        update_cell(grid, ctx.get_task_id(), gen);  // user-defined __device__ function
        return wrap();
    }
};
struct NextGen {
    uint32_t n_cells;
    __device__ uint32_t operator()(int& gen, int& n_gens) const {
        ++gen;
        return gen < n_gens ? n_cells : 0u;
    }
};

auto f = flow(rt).wave(Step{d_grid}, NextGen{n_cells}).finalize();
f.submit(-1, n_gens);
rt.launch_tasks();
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

The capacity functor receives the same arguments as the main functor and returns a `uint32_t` initial buffer size. It is a hint: a round that spawns more entries grows its buffer, and when an entry still cannot be stored the round pauses, the buffer grows and the round resumes, so no entry is dropped or run twice. See [Wave & Frontier](../concepts/wave-frontier.md#capacity-functor).

**Context methods:**

- `ctx.spawn(args...)`, `ctx.spawn(DIMS<M>, args...)` — write entries to the next frontier; `false` if not stored
- `ctx.reserve(n)` — atomically reserve `n` slots, returns base index
- `ctx.write(idx, args...)` — write entry at a reserved index; `false` if not stored
- `ctx.try_reserve(n, base)` — all-or-nothing reservation; `false` reserves nothing
- `ctx.reserve_team(team, n)`, `ctx.try_reserve_team(team, n, base)` — one reservation for a `.block<N>()` team
- `ctx.frontier_width()`, `ctx.round()`, `ctx.next_count()`, `ctx.next_capacity()`, `ctx.initial_capacity()` — round introspection
- `ctx.stop_requested()`, `ctx.request_stop()`, `ctx.yield(args...)` — stop scope and cooperative yield ([Stop Scopes](../concepts/stop-scopes.md))
- `ctx.get_task_id()` — entry index in the current buffer
- `ctx.get_block_rank()` — thread rank within cooperative block
- `ctx.kill_task()` — prevent continuation into the next flow stage

Entry arguments of type `andes::owned_span<T>` are owned by the entry and released after it runs ([Device Utilities](../concepts/device-utilities.md)).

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

auto bfs = flow(rt)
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
auto flow1 = flow(rt)
    .transform(MyOp{}).block_range<1, 256>();

// Op builder — applies to the wrapped operation
auto flow2 = flow(rt)
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>());
```

`Max` is capped at `ExecutorBlockSize` (default 256). A `static_assert` fires if exceeded.

---

## Tuning modifiers

These attach to the preceding operator.

| Modifier | Applies to | Effect |
|---|---|---|
| `.tune_fusion()` | a fusable op after a `.block_range<>()` op | During `.submit_autotune()`, use the same block size as the preceding tunable op, so the two stay fused. No effect otherwise. |
| `.saturate<W>()` | `recurse` | Once `W` recursive tasks are live in a round, `ctx.subtask` evaluates each child's subtree inline on one thread instead of spawning. The functor is unchanged. Folds when the recurse is followed by `.reduce(R)` with a static-combine reducer (the subtree's values are combined with `R::combine`) or directly by `.close()` (no reducer; see [Coarsening](#coarsening-saturate)). Other continuations take the ordinary spawn path. |
| `.saturate()` | `recurse` | Same, with the width detected at run time. Only valid when the recurse body does not depend on per-task identity such as `ctx.get_task_id()` (folded nodes see `0`). |
| `.saturate<W>()` / `.saturate()` | `frontier` (block size 1) | Once a round holds `W` entries (or about one GPU wave), `ctx.spawn` runs the child on the spawning thread right after the entry instead of writing it to the next buffer (see [Wave & Frontier](../concepts/wave-frontier.md#automatic-fold-saturate)). |
| `.saturate_range<Min, Max>()` | `recurse` | Make the saturation width an autotuning axis. |
| `.grain<G>()` | `frontier` (block size 1) | Each frontier thread processes `G` consecutive entries, so `G` times fewer blocks are launched. |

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

auto tree = flow(rt)
    .recurse(BinaryTreeRecurse{})
    .transform(CountOne{})
    .reduce(ReducerWrapper<SumReducer>{});

auto handle = tree.finalize_with_result().submit((uint64_t)3);
rt.launch_tasks();
// handle.get() returns 15 (1 + 2 + 4 + 8 tasks)
```

**Context methods:**

- `ctx.subtask(Functor{}, args...)` — spawn a child task with the given functor and arguments.

The functor passes itself (or any other compatible functor) to `subtask`; each child re-enters the recurse stage. See [`correctness_tests/static_test_lib/recurse_wrapper.cu`](https://github.com/SaltSystemsLab/andes/blob/main/correctness_tests/static_test_lib/recurse_wrapper.cu) for additional patterns (no-op, fixed-fanout, depth-bounded).

### Coarsening (`.saturate`)

With `.saturate<W>()` / `.saturate()` on the recurse, once the GPU is saturated `ctx.subtask` runs the child's subtree inline on the calling thread instead of spawning a task per node. Two continuations fold:

- **`.reduce(R)`** where `R` has a static `combine` (the `sum_reducer` family): the subtree is evaluated by serial recursion and contributes `R::combine` of its node values once. The recursion uses the device stack (`cudaLimitStackSize`); for recursions of unbounded depth set `ANDES_FOLD_MAX_DEPTH` (default 0 = off): past that many inline levels a child is spawned as a task instead, so the fold stays within the stack.
- **`.close()` directly after the recurse** (no reducer): node values are not consumed individually, so only side effects and the close's join matter. The subtree is walked iteratively with a small per-thread stack of pending children (no device-stack recursion, so arbitrarily deep searches fold). Every node body still runs exactly once; killed nodes arrive nowhere; the close fires if and only if some node arrives, forwarding the args of one arriving node (as it does unfolded: the close keeps one arrival). Stages after the close run once, as before.

The close fold applies when the recurse body runs with block size 1 and the flow has no `deterministic_reduce` / `deterministic_aggregate`. A child is pushed onto the fold stack when it has the same functor and argument types as the folded subtree's root and the stack has room (`ANDES_FOLD_STACK_BYTES`, default 1024 bytes, at most 64 entries); otherwise (another functor type, a full stack, a `DIMS<M>` fan-out, a heartbeat split) it is spawned as a real task, which folds again on its own. Not folded: coroutine states (`andes::coro_state`), recursions returning a monadic value (`Maybe<T>`), and a recurse followed by `transform` / `filter` before the close (those would have to run per node). Under a fold, `ctx.get_task_id()` / `ctx.get_tid()` are `0`, `ctx.saturated()` is `true`, `ctx.yield(F{}, args...)` continues inline, and a stop requested on the flow's scope ends the folded subtree between nodes. `andes::is_fold_ctx_v<Ctx>` is true when a body runs inline under a fold. The body must compile against the fold context, which provides `subtask`, `kill_task`, `yield`, `saturated`, the stop-scope calls, `get_tid` / `get_task_id` and `get_block_rank`.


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

auto flow1 = flow(rt)
    .device_subflow(SpawnWork{})
    .transform(UseResult{});  // receives int
```

See [Device Flows](../concepts/device-flows.md) for the full guide.

---

## load()

Copy a host-visible buffer chosen at run time into fresh device memory, mid-flow.

**Signature:**
```cpp
#include <andes/operations/load.cuh>     // not included by andes.cuh

template<typename Fn>
auto load(Fn func)     // func(ctx, args...) -> andes::host_span<T>{const T* data, uint64_t n}
```

**Fusable:** No

The functor returns an `andes::host_span<T>` describing what to fetch (any device-accessible memory, such as pinned or managed host memory). `.load()` expands into ordinary operators (`transform -> for_each -> transform -> close`) whose thread count scales with `n`, and the next stage receives an `andes::device_span<T>{T* data, uint64_t n}`. The buffer is allocated with `andes::global_malloc` and belongs to the flow: free it on the device with `andes::global_free(span.data)` when done. Large spans spawn up to about 2M threads in one group, which the default executor configuration supports.

```cpp
struct PickRow {
    const float* base; uint64_t width;
    template<typename Ctx>
    __device__ host_span<float> operator()(Ctx&, int row) const {
        return host_span<float>{base + row * width, width};
    }
};
struct SumAndFree {
    template<typename Ctx>
    __device__ CudaTuple<float> operator()(Ctx&, device_span<float> s) const {
        float acc = 0.f;
        for (uint64_t i = 0; i < s.n; ++i) acc += s.data[i];
        global_free(s.data);
        return wrap(acc);
    }
};

auto h = flow(rt).load(PickRow{managed_matrix, W}).transform(SumAndFree{})
             .finalize_with_result().submit(3);
rt.launch_tasks();
float row_sum = h.get();
```

---

## wrap_in() / unwrap_present() / unwrap_or()

Run part of a flow over an optional value (`andes::Maybe<T>`, from `<andes/utils/monad_traits.cuh>`).

**Signatures:**
```cpp
template<template<typename> class M>
auto wrap_in()                     // T -> M<T> via M<T>::pure

auto unwrap_present()              // Maybe<T> -> T, dropping empty elements

template<typename D>
auto unwrap_or(D default_value)    // Maybe<T> -> T, replacing empty elements with default_value
```

**Fusable:** Yes

Between entry and exit, `transform` and `filter` functors are written against the unwrapped type `T`; Andes lifts them automatically. An empty value skips the lifted functors. A transform may also return `Maybe<U>` itself to produce an empty value. A flow can also be submitted with a `Maybe<T>` argument directly instead of using `wrap_in`.

```cpp
auto f = flow(rt)
    .wrap_in<andes::Maybe>()
    .transform([] __device__ (auto&, int x) {          // sees int
        return x > 0 ? andes::Maybe<int>{x * 2} : andes::Maybe<int>{};
    })
    .unwrap_or(0)                                       // empty -> 0
    .transform([=] __device__ (auto&, int v) { atomicAdd(d_total, v); return wrap(); })
    .finalize();
```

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

auto flow1 = flow(rt)
    .transform(TileSum{})
    .block<256>();  // run TileSum with 256 threads/block; the functor
                    // partitions that into eight 32-thread tiles
```

---

## Shared memory: ctx.allocate() vs ctx.smem_alloc_block()

| Call | Scope | Notes |
|---|---|---|
| `ctx.allocate(n_bytes)` | one task | Bump allocation from the block's dynamic shared memory. Works at any block size. |
| `ctx.allocate(n_bytes, team)` | a team | Collective: every thread of `team` calls it and gets the same pointer. |
| `ctx.smem_alloc_block(n_bytes)` | the whole CUDA block | Collective over the block, keeps the pointer in the shared address space (faster loads/stores). Every thread must call it together; do not mix with `allocate()`. Only valid in a `.block<N>()` stage with `N > 1`: in a block-size-1 task the call is a compile-time error (`static_assert`). |
| `ctx.smem_scratch(n_bytes)` | the whole CUDA block | One block-wide region at a fixed offset; no synchronization. |

The per-launch dynamic shared-memory size is the executor's `smem_bytes` unless the flow declares `.smem<N>()` (below).

---

## finalize()

Prepare flow for execution without result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize();
finalized.submit(42);
rt.launch_tasks();
```

---

## finalize_with_result()

Prepare flow for execution with result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(42);
rt.launch_tasks();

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

## smem<N>()

Declare the dynamic shared-memory size of the flow's typed fast-path kernels (`close`, `transform`, `filter`). Call it after the last operator and before `finalize()` / `finalize_with_result()`.

```cpp
auto f = flow(rt).for_each(Spawn{}).transform(F{}).close<256>().smem<0>().finalize();
```

`N == 0` launches with no dynamic shared memory, which gives the highest occupancy but makes any `ctx.allocate()` call trap. `N > 0` reserves exactly `N` bytes. Without `.smem<N>()` the executor's `smem_bytes` is used.

---

## with_timer()

Time a flow with CUDA events. Available on the result of `finalize_with_result()`.

```cpp
auto h = flow(rt).transform(F{}).reduce(sum_reducer<int>())
             .finalize_with_result()
             .with_timer("my_flow")       // optional name: prints "[andes timer] my_flow: <ms> ms"
             .submit(5);
rt.launch_tasks();
int v = h.get();                          // first get() records the stop event
float ms = h.timer_ms();
```

The interval covers submit through completion of the flow's device work.

---

## Context types

Each operator's functor receives a `Context&` as its first parameter, but the *concrete type* of that context varies with the operator. The functor's `template<typename Context>` makes this transparent — but knowing which methods are available where helps when you're hunting through autocomplete or compiler errors.

| Operator | Context type | Useful methods |
|---|---|---|
| `transform`, `filter`, `aggregate` | `TaskPathContext` | `get_task_id()`, `get_coords()`, `get_block_rank()`, `get_block_team()`, `template get_tile_team<N>()`, `stop_requested()`, `request_stop()` |
| `for_each` | `TaskPathContext` | as above, plus the spawn dimensions are reflected in `get_coords()` for downstream stages |
| `recurse` | `TaskPathContext` (with `in_recurse=true`) | as above, plus `ctx.subtask(Functor{}, args...)` to spawn children |
| `scan`, `sort` / `top_k` / `sort_comparator`, `reduce_by_key` downstream stages | `TaskPathContext` | `get_task_id()` is the logical index, the sorted position (rank), or the dense key index respectively |
| `wave` (all forms) | `WaveContext` | `get_task_id()`, `get_block_rank()`, `get_block_team()`, `template get_tile_team<N>()`, `allocate(...)`, `stop_requested()`, `request_stop()` |
| `frontier` | `FrontierContext` | `spawn(args...)`, `reserve(n)`, `write(idx, args...)`, `try_reserve(n, base)`, `reserve_team(team, n)`, `frontier_width()`, `round()`, `next_count()`, `next_capacity()`, `stop_requested()`, `request_stop()`, `get_task_id()`, `get_block_rank()`, `kill_task()` |
| `device_subflow` | the parent operator's context | call `flow(ctx.executor)` to build a flow on-device; `ctx.round` is the submission round |

### Querying the context family at compile time

The concrete context type (`TaskPathContext<...>`, `WaveContext<...>`, `FrontierContext<...>`) is parameterized by flow-chain details that aren't known when an operator is first attached, so each operator's *holder* struct publishes a `context_tag` alias naming the context *family* instead. Three tag types live in the `andes::` namespace:

| Tag | Operators that use it |
|---|---|
| `andes::task_path_context_tag` | `transform`, `filter`, `reduce`, `for_each`, `aggregate`, `aggregate_by_key`, `recurse`, `device_subflow`, `while_loop` predicate |
| `andes::wave_context_tag` | `wave` (all forms) |
| `andes::frontier_context_tag` | `frontier` |

Use them for compile-time dispatch:

```cpp
template<typename Holder>
constexpr bool is_wave_op =
    std::is_same_v<typename Holder::context_tag, andes::wave_context_tag>;
```

For finer-grained capability checks (e.g. "does this context have `spawn`?"), use a SFINAE check or concept on the method itself, such as `decltype(std::declval<Ctx&>().spawn(...))`.

## Block-size sugar

Three method names show up around block sizing. They all mean roughly the same thing, but the chaining is different:

| Form | Effect |
|---|---|
| `.transform(F{}).block<256>()` | Set block size on the operation you just added. Most common. |
| `.transform(op(F{}).block<256>())` | Configure the operation *before* attaching it. Useful when you want to apply `.block()` / `.block_range()` to a freshly-constructed op without nesting parens awkwardly. |
| `.transform(F{}).block_range<1, 256>()` | Mark the operation as autotunable. The default block size is `Min`; `.submit_autotune()` sweeps powers of two up to `Max`. See [Autotuning](../autotuning.md). |

Operations with different block sizes do not fuse — pick the same size across a chain of `transform`/`filter` if you want one kernel launch.

## Next Steps

- See [Examples](../examples/index.md) — runnable programs grouped by operator and pattern
- View [Full API Reference](../doxygen/html/index.html) for implementation details
