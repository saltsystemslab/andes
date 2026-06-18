# Design: Parlay-style Primitives — `scan`, `pack`/`partition`, `flatten`

Status: **partially implemented** (`feat/flow-usability`) — `pack`/`flatten`
ship as aggregate sugar; `scan`/`exclusive_scan`/`partition` ship as
first-class operators. See "Implementation status" at the bottom.

Andes already ships `reduce`, `deterministic_reduce`, `filter`, `aggregate`,
and `aggregate_by_key`. This document specifies three missing data-parallel
primitives from the ParlayLib vocabulary:

- **`scan`** — inclusive / exclusive prefix-sum over the element stream,
- **`pack` / `partition`** — predicate compaction into dense output,
- **`flatten`** — concatenate per-element variable-length outputs into one
  dense stream.

All three are *collective* (they need to see the whole element population),
so each is modeled on **`aggregate`**, which is Andes' existing "collect all
elements into a shared structure, then hand the structure downstream"
primitive. The implementation template is therefore:

1. a `lambda_holder<F, operator_type::XXX, false>` chain node (non-fusable —
   it is a collection barrier), exactly like `.aggregate` at
   `flow.cuh:2592-2602`;
2. an injected `BUILD_METADATA` holder
   (`metadata_builder_holder`, `flow.cuh:671`) that allocates the primitive's
   metadata into `ctx.current_task->reducer_ptr`;
3. an injected `EXTRACT_*_RESULT` + `*_PASSTHROUGH` pair
   (mirroring `extract_aggregate_result_holder` `flow.cuh:783` and
   `aggregate_passthrough_holder` `flow.cuh:793`) that pulls the finished
   structure out of metadata and forwards it downstream;
4. metadata-slot assignment via the existing `MetadataSlotAssigner`
   (`metadata_slots.cuh`) and injection at the segment boundary
   (`metadata_injection.cuh:102-149`).

The shared collection structure is `ConcurrentVector<T>`
(`concurrent_vector.cuh`): `push_back` (lock-free, `:167`), `size()` (`:260`),
`operator[]` (`:262`), and `bulk_init` (`:211`). This is the exact substrate
`aggregate` uses (`AggregateMetadata<T>`, `reduce.cuh:132`).

> **Two-phase rule.** `scan`, `pack`/`partition`, and `flatten` all need the
> full population before they can emit dense output. Like `aggregate`, they
> collect during the operator round, and their `EXTRACT_*_RESULT` (which runs
> after all contributing tasks finalize, gated by `ReducerMetadataBase::
> pending_defers` / `try_finalize`, `reduce.cuh:25`) performs the second pass
> (prefix sums / compaction) and produces the dense vector. **None of the
> three is fusable** — each is a barrier.

---

## 1. `scan` — inclusive / exclusive prefix sum

### Flow API

```cpp
// inclusive (default): out[i] = a[0] ⊕ a[1] ⊕ ... ⊕ a[i]
template<typename Combine, typename Proj = identity>
__host__ __device__ auto scan(Combine combine, Proj proj = {});

// exclusive: out[0] = identity, out[i] = a[0] ⊕ ... ⊕ a[i-1]
template<typename Combine, typename T, typename Proj = identity>
__host__ __device__ auto exclusive_scan(Combine combine, T identity, Proj proj = {});
```

- `Combine` is an associative binary op `(Ctx&, T, T) -> T` (same shape as a
  reducer's combine). `Proj` maps each incoming element to the scanned value
  `T` (defaults to identity for already-`T` streams).
- Result handed downstream: `ConcurrentVector<T>*` whose element `i` is the
  prefix at the element that arrived in slot `i`. Downstream ops chain off the
  vector pointer exactly as `aggregate` does today.

> **Ordering caveat.** Plain `scan` uses `aggregate`'s arrival order
> (non-deterministic across runs). For a stable permutation, the
> `deterministic_aggregate` slot-ordering machinery
> (`det_aggregate_view.cuh` / `det_aggregate_join.cuh`,
> `DETERMINISTIC_AGGREGATE` op) gives spawn-index order; a
> `deterministic_scan` built on that path is the natural v2 and is the only
> correct option when prefix *semantics by input order* matter. v1 `scan`
> documents that it scans in collection order — useful for histogram-style
> "running totals over a bag" but not for "prefix of the input sequence."

### operator_type & holder

Add `SCAN` to the `operator_type` enum (`flow.cuh:490`) and
`metadata_type::SCAN` (`flow.cuh:598`). The chain node is
`lambda_holder<Combine, operator_type::SCAN, false, slot>`; `fusable = false`.
Injected helpers: `extract_scan_result_holder` + `scan_passthrough_holder`
(verbatim copies of the aggregate pair, retyped).

### Metadata

```cpp
template<typename T>
struct ScanMetadata : ReducerMetadataBase {
    ConcurrentVector<T>* values;     // raw projected values, collected during SCAN round
    ConcurrentVector<T>* prefixes;   // dense output, filled by extract phase
    bool     exclusive;
    T        identity;               // used only when exclusive
    __device__ bool try_finalize() override;       // when pending_defers hits 0, run the scan
    __device__ void release_resources() override;  // free both vectors' backing
};
```

### Device algorithm (maps to the round executor)

- **SCAN round (collection):** each element task computes `proj(elem)` and
  `values->push_back(v)` (lock-free, `concurrent_vector.cuh:167`). Records its
  slot index (the `push_back` return value) — that *is* the position the
  prefix will be written to.
- **Extract phase (second pass):** `extract_scan_result_holder` runs once the
  contributing tasks settle (`try_finalize`). It performs the prefix sum over
  `values` into `prefixes`. Because `values->size()` is known at this point,
  this is a standard work-efficient scan: a `for_each`-style spawn of
  `ceil(n / block)` blocks doing a per-block local scan + block-sum array +
  a second pass adding scanned block sums. Concretely we **submit a small
  internal sub-flow** from the extract holder (the same device-side
  submit pattern `device_subflow` uses, `flow.cuh:3445`) so the prefix passes
  run as their own executor rounds rather than serially on one thread. For
  small `n` (≤ block size) it scans inline in one block.
- The finished `prefixes` vector pointer is forwarded by
  `scan_passthrough_holder`.

**Span/work:** collection is one round at the element width; the prefix sum
adds `O(log n)`-ish rounds (block scan + carry). Reflected automatically in
the work/span analyzer.

**Fusable:** no (barrier).

---

## 2. `pack` / `partition` — predicate compaction

### Flow API

```cpp
// keep elements where pred is true, in dense order → ConcurrentVector<T>*
template<typename Pred, typename Proj = identity>
__host__ __device__ auto pack(Pred pred, Proj proj = {});

// like pack but returns BOTH sides: kept and rejected
template<typename Pred, typename Proj = identity>
__host__ __device__ auto partition(Pred pred, Proj proj = {});
```

- `Pred` is `(Ctx&, T) -> bool`. `pack` forwards a single
  `ConcurrentVector<T>*` of the kept (projected) elements.
- `partition` forwards a `CudaTuple<ConcurrentVector<T>*, ConcurrentVector<T>*>`
  (kept, rejected). Both are dense.

`pack` differs from `filter`: `filter` thread-kills the false elements and the
survivors continue *individually* in arrival positions; `pack` produces a
single **dense, addressable** vector the next operator can index. `pack` is
"filter + compact to an array"; `filter` never materializes an array.

### operator_type & holder

Add `PACK` and `PARTITION` to `operator_type` and `metadata_type`. Chain node
`lambda_holder<Pred, operator_type::PACK, false, slot>`. Injected
`extract_pack_result_holder` / `pack_passthrough_holder`.

### Metadata

```cpp
template<typename T>
struct PackMetadata : ReducerMetadataBase {
    ConcurrentVector<T>* kept;
    ConcurrentVector<T>* rejected;   // nullptr for pack, allocated for partition
    bool keep_rejected;
    __device__ void release_resources() override;
};
```

### Device algorithm

This one is *one-pass* and the simplest of the three: `ConcurrentVector` is
itself a dense compactor.

- **PACK round:** each element evaluates `pred`. If true, `kept->push_back(proj(elem))`;
  for `partition`, the false branch does `rejected->push_back(...)`. The
  lock-free `push_back` atomically reserves a dense slot
  (`concurrent_vector.cuh:167-190`), so the output is already compacted with no
  prefix-sum pass needed.
- **Extract phase:** trivial — `extract_pack_result_holder` just reads the
  vector pointer(s) out of metadata and forwards them (like
  `extract_aggregate_result_holder`). No second pass.

Because there is no second pass, `pack`/`partition` are the closest of the
three to plain `aggregate` — they are essentially `aggregate` with a predicate
gate (and, for `partition`, a second collection vector). Implementation should
literally start by copying the aggregate holder + injection wiring and adding
the predicate / second vector.

**Span/work:** one round at element width. **Fusable:** no.

> **Stable order note:** like `scan`, dense positions follow `push_back`
> arrival order, not input order. A `deterministic_pack` on the
> `DETERMINISTIC_AGGREGATE` slot path is the order-stable v2.

---

## 3. `flatten` — concatenate nested per-element outputs

### Flow API

```cpp
// Each element produces 0..k outputs; flatten concatenates them densely.
template<typename Expand>
__host__ __device__ auto flatten(Expand expand);
```

- `Expand` is `(Ctx&, T) -> some iterable of U` — concretely, the functor is
  handed a sink and pushes its outputs: `(Ctx&, T, Sink<U>&) -> void`, where
  `Sink::emit(U)` appends to the shared output. (Sink-style avoids needing a
  device-side dynamic container return type, which the type tracer can't
  introspect.) Forwards `ConcurrentVector<U>*` downstream.

`flatten` is the dual of `for_each`: `for_each` spawns child *tasks* per
element (fan-out into the queue); `flatten` collects child *values* per
element into one dense stream (fan-in to a vector). It is `aggregate` where
each element may push **more than one** value.

### operator_type & holder

Add `FLATTEN` / `metadata_type::FLATTEN`. Chain node
`lambda_holder<Expand, operator_type::FLATTEN, false, slot>`. Injected
`extract_flatten_result_holder` / `flatten_passthrough_holder`.

### Metadata

```cpp
template<typename U>
struct FlattenMetadata : ReducerMetadataBase {
    ConcurrentVector<U>* out;
    __device__ void release_resources() override;
};
```

### Device algorithm

- **FLATTEN round:** each element constructs a `Sink` bound to
  `metadata->out` and calls `expand(ctx, elem, sink)`. Each `sink.emit(u)` is
  an `out->push_back(u)` — the lock-free atomic reservation
  (`concurrent_vector.cuh:167`) handles the variable, racing fan-in from all
  elements with no host-known total. This is the key property: `ConcurrentVector`
  grows on demand, so we never need to know `Σ k_i` ahead of time.
- **Extract phase:** read `out` pointer, forward. No second pass.

**Span/work:** one round; the round's effective width is `Σ k_i` pushes (the
analyzer counts the task width, not the push count — see the note below).
**Fusable:** no.

> **Width caveat for the analyzer.** `flatten`'s per-task work is the number of
> emits, which is data-dependent and not encoded in the queue bucket (the task
> is still a single element). The work/span analyzer will undercount `flatten`
> work for this reason. Documented; a v2 could push the emit count into a
> `ws`-style counter.

---

## Summary table

| Primitive | New op_type(s) | Passes | Output forwarded | Fusable | Closest existing template |
|-----------|----------------|--------|------------------|---------|---------------------------|
| `scan` / `exclusive_scan` | `SCAN` | 2 (collect + prefix) | `ConcurrentVector<T>*` | no | aggregate + a prefix sub-flow |
| `pack` | `PACK` | 1 | `ConcurrentVector<T>*` | no | aggregate + predicate gate |
| `partition` | `PARTITION` | 1 | `CudaTuple<CV<T>*, CV<T>*>` | no | aggregate + 2nd vector |
| `flatten` | `FLATTEN` | 1 | `ConcurrentVector<U>*` | no | aggregate + multi-push sink |

## Implementation order (lowest risk first)

1. **`pack` / `partition`** — pure copy of the `aggregate` holder + injection
   pair with a predicate gate (and a second vector for `partition`). No second
   pass, no sub-flow. This is the safest and should land first; it validates
   the "new collective op on the aggregate template" recipe end-to-end.
2. **`flatten`** — same template, swap the single `push_back` for a sink that
   can push many. Only new surface is the `Sink<U>` type and the functor
   signature `(Ctx&, T, Sink<U>&)`.
3. **`scan`** — highest risk: it needs the *second pass* (prefix sum), which
   means the extract holder must submit an internal sub-flow (device-side
   submit, `flow.cuh:3445`) or, for the v1, fall back to a single-thread serial
   scan in the extract holder for correctness, with a TODO to parallelize. The
   serial-extract v1 is correct and simple; the parallel prefix sub-flow is the
   optimization.

## Shared risks / notes

- **Metadata-slot collisions.** Each new op that needs metadata must be added
  to `MetadataSlotAssigner`'s set of metadata-bearing ops
  (`metadata_slots.cuh`) and to the segment-splitting logic in
  `metadata_injection.cuh` (segments split at REDUCE/AGGREGATE; the new ops
  split there too). Miss this and `ctx.current_task->reducer_ptr` aliases a
  neighbor's metadata.
- **Type tracer.** Each `extract_*_result_holder` must expose the same
  `result_type_with_args` / `ComputeIntermediateResultImpl` shape the
  aggregate extract holder does so `finalize_with_result` deduces the
  `ConcurrentVector<T>*` downstream type. This is the second-highest risk after
  `scan`'s second pass — copy the aggregate extract holder's type members
  exactly.
- **Functors need explicit return types** (project rule). `Combine`, `Pred`,
  `Proj`, and `Expand` must all use explicit return types, never `auto` with
  arg introspection, or the reduce/finalize tracer hard-errors.
- **Determinism.** v1 of all three uses arrival order (non-deterministic).
  Order-stable variants ride the existing `DETERMINISTIC_AGGREGATE` slot path;
  scope them as v2 to keep v1 small.

---

## Implementation status (feat/flow-usability)

`pack` and `flatten` ship as composition sugar over the already-wired filter +
aggregate operators (see below). `scan`/`exclusive_scan` and `partition` now
ship as **first-class operators** following the recipe at the top of this doc:
new `operator_type` / `metadata_type` entries, dedicated metadata structs,
metadata-slot assignment, segment-boundary injection, type-tracer wiring, and
device-side runtime handlers.

**Shipped — first-class `flow::scan` / `flow::exclusive_scan` / `flow::partition`:**

- New `operator_type::{SCAN, EXTRACT_SCAN_RESULT, PARTITION,
  EXTRACT_PARTITION_RESULT}` and `metadata_type::{SCAN, PARTITION}`
  (`flow.cuh`). **Appended at the END of the `operator_type` enum** so the
  integer values that `submit_autotune.cuh`'s index-based `classify_op` relies
  on are not shifted.
- Metadata (`reduce.cuh`): `ScanMetadata<T, Reducer>` (collects into `values`,
  fills `prefixes` in a second pass) and `PartitionMetadata<T>` (one pass into
  `kept` / `rejected`). A new `ReducerMetadataBase::run_second_pass()` virtual
  (default no-op) lets scan's prefix pass run in the EXTRACT continuation's
  round — after the collection round has fully drained, so every push is
  visible.
- Holders: `scan_holder<Proj, Reducer, Exclusive>` stores the projection as
  `lambda` so the existing tracer recovers T unchanged; the Reducer rides as a
  type param. `partition` reuses `lambda_holder<…, PARTITION, …>` with a
  `partition_adapter` functor returning `CudaTuple<bool, U>`. Injected
  `extract_scan_result_holder` / `extract_partition_result_holder`.
- Injection (`metadata_segments.cuh`), slot assignment (`metadata_slots.cuh`),
  tracer (`finalized_flow.cuh` `ComputeIntermediateResultImpl` +
  `flow_types.cuh` `ComputeHolderOutput`), BUILD_METADATA + runtime handlers
  (`task.cuh`) all mirror the AGGREGATE / DETERMINISTIC_AGGREGATE pair.
- `scan` forwards `ConcurrentVector<T>*` (the dense prefixes); `partition`
  forwards `CudaTuple<ConcurrentVector<T>*, ConcurrentVector<T>*>`
  (kept, rejected). The partition finalize gate races every thread on the
  `kept` vector's CAS (exactly one winner), with the round model providing the
  collect→emit barrier — same discipline as AGGREGATE.
- Tests: `correctness_tests/{scan,partition}_tests.cpp` + 3-layer wrappers.

**Still deferred / v2:**

- **scan's parallel prefix pass.** v1 runs the prefix scan *serially* on one
  thread in `ScanMetadata::run_second_pass()` (correct, O(n)). The documented
  v2 — a work-efficient block-scan + carry via an internal sub-flow submitted
  from the extract holder — is the optimization; the operator type surface does
  not change when it lands.
- **Order stability.** `scan` and `partition` v1 use collection (arrival)
  order, not input order. Input-ordered `deterministic_scan` /
  `deterministic_partition` ride the `DETERMINISTIC_AGGREGATE` slot path (v2).
- **`flatten` first-class.** Still composition sugar over aggregate's
  LocalVector path (below); not yet promoted to a first-class `FLATTEN`
  operator.

**Shipped (`flow::pack`, `flow::flatten` — `flow.cuh`):**

- `pack(pred)`  ≡  `.filter(pred).aggregate(pack_identity_proj{})`
  → dense `ConcurrentVector<T>*` of survivors. `filter` thread-kills
  non-matching elements; `aggregate` collects survivors densely. This is
  exactly predicate compaction, built from two fully-tested operators.
- `pack(pred, proj)`  ≡  `.filter(pred).aggregate(pack_proj_adapter<Proj>{proj})`
  — collects `proj(ctx, x)` instead of `x`.
- `flatten(expand)`  ≡  `.aggregate(expand)` where `expand` returns a
  `LocalVector<U>` / shared-vector pointer; the aggregate LocalVector path
  (`task.cuh` AGGREGATE handler, the `is_local_vector_ptr` branch)
  concatenates every element's outputs densely. `flatten` is a thin,
  intention-revealing alias documenting the fan-in pattern.

Both reuse aggregate's existing metadata, runtime handler, and type tracer
unchanged, so there is no new operator-type surface to verify.

**Formerly deferred — now shipped as first-class operators:**

`partition(pred[, proj])` and `scan` / `exclusive_scan(reducer[, proj])` are
implemented per the recipe at the top of this doc. See the "Shipped —
first-class" subsection above for the full site list. `scan`'s prefix pass is
serial in v1 (the parallel sub-flow scan and the order-stable `deterministic_*`
variants remain the documented v2 work).
