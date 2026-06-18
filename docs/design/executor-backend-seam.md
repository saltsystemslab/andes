# Executor Backend Seam (Phase 0)

> Status: design. Implemented incrementally by the `feat/work-stealing` track.
> This document is the **Phase 0** deliverable: define a backend-agnostic seam
> so the work-stealing executor can be dropped in behind the same front-end
> without a sweeping rename across the codebase.

## Goal

Today the entire front-end (Flow / FinalizedFlow / the Context types / every
operation `run()` body) is *already* templated on the executor type
(`flow<ExecutorType, Holders...>`, `FinalizedFlow<FlowType, ExecutorType>`,
`TaskPath<FlowType, ExecutorType>`). That is the good news: the executor is a
type parameter, not a hard dependency.

The bad news: the front-end calls a handful of **concrete** executor methods
whose *signatures and semantics* assume the bulk-synchronous, level-synchronous,
three-queue, round-indexed model. The single most pervasive coupling is the
opaque `uint32_t round` argument that is threaded through `run()`, every
`Context`, and every `submit()/defer()/defer_free()` call.

Phase 0 introduces:

1. A documented **`ExecutorBackend`** concept (`include/andes/core/executor_backend.cuh`)
   that captures *exactly* the surface the front-end needs.
2. A `BulkSyncExecutor` alias for today's `Executor`, with `Executor` kept as a
   backward-compatible alias so no existing TU changes.
3. A thin **`round`-as-opaque-token** convention so a future backend can ignore
   it (the work-stealing backend treats `round` as a don't-care / epoch hint).

Phase 0 is **additive**: existing behavior must remain byte-for-byte identical.
No method bodies in `task_executor.cuh` change semantics.

---

## The complete round/queue coupling surface

Every site below names a method the front-end calls on `ExecutorType*` (or
reads off a `Context`) that today assumes the round/queue model. These are the
sites a new backend must satisfy. Grouped by concern. Line numbers are against
the tree at the time of writing.

### A. Device-side task submission — `executor->submit(task, round)`

The hottest path. `Executor::submit` (`task_executor.cuh:1181`) routes to
`queues[round % 3].enqueue(task, total_threads)`, bucketed by
`next_pow2(n_threads_in_task * block_size)`. The `round` argument *selects the
accumulation queue*; this is the core of the round model.

Call sites in the front-end:

| File | Line | Context |
|------|------|---------|
| `core/task_path.cuh` | 454 | `TaskPathContext::submit_next_task` → `executor->submit(next, round)` |
| `core/task_path.cuh` | 687, 717 | for_each child spawn → `executor->submit(new_task, round)` |
| `core/task_path.cuh` | 1308 | `flow::submit` (device fire-and-forget) |
| `core/task.cuh` | 2209, 2313, 2641, 2668, 2709 | skip-task submission (`ctx.executor->submit(skip_task, ctx.round)`) |
| `core/task.cuh` | 2486, 2778 | subflow task submission (`ctx.executor->submit(subflow_task, ctx.round)`) |
| `core/task.cuh` | 3201, 3227 | generic next-task submission |
| `core/recurse_task.cuh` | 95 | recurse child submission (`executor->submit(next, round)`) |
| `core/wave.cuh` | 199, 274, 363 | wave continuation (`exec->submit(next, 0)` — note hard-coded 0) |
| `core/frontier.cuh` | 266, 302 | frontier continuation (`exec->submit(next_task, 0)`) |
| `core/finalized_flow.cuh` | 778 | seed-task submission in `submit_with_future_kernel` (`executor->submit(first_task, 2)`) |
| `core/task_path.cuh` | 1271, 1308 + `flow.cuh` 3518 | device `flow::submit` / `DeviceFinalizedFlow::submit` |

**Observation:** wave/frontier already pass a *constant* round (`0`) — they
self-relaunch via CDP2 tail-launch and do not actually depend on the value.
The seed path passes `2` (an arbitrary "first accumulation" slot, `2 % 3`).
This tells us `round` is already semi-opaque at several call sites.

### B. Device-side deferral — `executor->defer(task)`

`Executor::defer` (`task_executor.cuh:1194`) pushes onto `holder_queue`'s active
queue, for tasks blocked on an unresolved future. Re-tried at round boundaries
by `drain_holder_queue`. No `round` argument, but the *mechanism* (holder queue
swap/drain, deadlock-breaker on zero-progress) is round-boundary driven.

Call sites:

| File | Lines |
|------|-------|
| `core/task.cuh` | 1250, 1272, 1335, 1739, 2562, 2813, 3616, 4085, 4235, 4337, 4391, 4417, 4512, 4544, 4606, 4640 |
| `core/task_path.cuh` | 1304, 1310 |
| `core/finalized_flow.cuh` | 774, 781 (`executor->defer(first_task)`) |
| `flow.cuh` | 3510, 3520 (`DeviceFinalizedFlow`) |

### C. Deferred reclamation — `executor->defer_free(ptr, rounds_remaining)`

`Executor::defer_free` (`task_executor.cuh:1213`) encodes a 0..15
rounds-remaining counter in the low 4 bits of the pointer and pushes onto
`free_queue`. Drained by `drain_free_queue` once per round. This is **the
reclamation scheme** and is the deepest round coupling: the *unit of time* is a
round.

Call sites (front-end wrappers, not the executor itself):

| File | Lines |
|------|-------|
| `core/task_path.cuh` | 386 (`TaskPathContext::defer_free`), 401 (`allocate_scratch`) |
| `core/task.cuh` | 789 (`GpuTaskBase`-adjacent wrapper), 800 (scratch) |

The `rounds_remaining` parameter (max 15) is *semantically* "free this N
grace-periods from now". Under work-stealing there are no rounds, so this maps
to an **epoch / grace-period** count (see `work-stealing-executor.md` §
Reclamation).

### D. The `round` field on Context and TaskPath

`round` is stored as state, not just passed:

| File | Line | What |
|------|------|------|
| `core/task_path.cuh` | 285 | `TaskPath::round` member |
| `core/task_path.cuh` | 295, 301 | constructors take `uint32_t r` |
| `core/task_path.cuh` | 330 | `set_executor(exec, r)` stores round |
| `core/task_path.cuh` | 342 | `TaskPathContext::round` member |
| `core/task_path.cuh` | 814, 817 | `make_context(...)` stamps `ctx.round` |
| `core/task_path.cuh` | 866 | `make_recurse_context(...)` |
| `core/task_base.cuh` | 96 | `virtual run(allocator, round, tid, block_id)` — `round` is part of the **task vtable ABI** |
| `core/task_base.cuh` | 74 | `run_fn_t = bool(*)(GpuTaskBase*, smem_allocator, uint32_t, uint64_t, uint32_t)` — devirtualized run ABI also carries round |
| `core/task_base.cuh` | 101 | `launch_custom_kernel(..., round, ...)` |

`ctx.round` is consumed only to be *passed back* into `submit/defer` and into
`set_executor` for nested subflows (`task.cuh:2420, 2733` —
`subflow_taskpath->set_executor(ctx.executor, ctx.round)`). **No operation does
arithmetic on `round` or branches on its value.** It is purely a token the
front-end carries from "where I was dispatched" to "where I submit my
children". This is the key insight that makes the seam cheap.

### E. Host-side launch & lifecycle

| File | Line | Method |
|------|------|--------|
| `task_executor.cuh` | 1290 | `launch_tasks()` — host entry, launches `executor_main_kernel<<<1,128>>>` |
| `task_executor.cuh` | 972 | `generate_on_device(...)` / `Builder::build()` |
| `task_executor.cuh` | 1044 | `free_on_device(...)` |
| `finalized_flow.cuh` | 984, 1079, 1108 | `executor->launch_tasks()` (autotune + submit) |
| `utils/scoped_runtime.cuh` | `register_executor` | executor registers for atexit cleanup |

`launch_tasks()` is the only host-visible execution call and is already
backend-agnostic in *shape* (no args, blocks until drain). A work-stealing
backend implements the same signature with a persistent megakernel launch.

### F. Reads the front-end does NOT make (good news)

The front-end never calls `get_task`, `get_n_live_tasks`, `reset_queue`,
`get_reset_task`, `queue_reset_block`, `submit_smem_batched_tasks`, or touches
`queues[]` / `holder_queue` / `free_queue` directly. Those are **internal** to
`executor_main_kernel` and the `*_tasks_kernel` family (`task_executor.cuh`
anonymous namespace). A new backend re-implements the kernels entirely and need
not expose any of these. **The seam therefore only needs A–E.**

---

## The `ExecutorBackend` concept

Minimal surface, expressed as a C++20 concept *plus* a documented prose
contract (concepts can't express device-side semantics, and per the repo memory
note, `requires`-expressions that *call* `__device__`-only functions miscompile
on nvcc 12.4 vs 12.8 — so we keep the concept to *member-presence* checks via
`std::void_t`/`decltype` SFINAE detectors and put the semantic contract in
comments).

```cpp
// include/andes/core/executor_backend.cuh  (Phase 0)
namespace andes {

// Detector idioms (SFINAE, NOT requires{ T::f(); } — see nvcc 12.4/12.8 note).
template <typename E, typename = void> struct has_submit : std::false_type {};
template <typename E>
struct has_submit<E, std::void_t<decltype(
    std::declval<E&>().submit(std::declval<typename E::TaskType>(), uint32_t{}))>>
    : std::true_type {};
// ... has_defer, has_defer_free, has_launch_tasks ...

// Concept: a type usable as an Andes executor backend by the front-end.
// All device methods; host method launch_tasks().
template <typename E>
concept ExecutorBackend =
    has_submit<E>::value &&
    has_defer<E>::value &&
    has_defer_free<E>::value;
}
```

### Contract (prose — the part the concept can't encode)

A conforming backend `E` provides:

* `using TaskType = ...;` — pointer to the task base (`GpuTaskBase*`).
* `static constexpr uint32_t ExecutorBlockSize;`
* **Device** `void submit(TaskType t, uint32_t epoch_token)` — make `t`
  runnable. `epoch_token` is an **opaque scheduling hint**, NOT a queue index.
  The bulk-sync backend interprets it as `round`; the WS backend ignores its
  value (it may use it only as an epoch hint for reclamation ordering). A
  backend MUST NOT require the caller to compute the token from scheduler
  internals — passing the token the front-end received via `ctx.round` (or a
  constant like the wave/frontier path already does) must always be valid.
* **Device** `void defer(TaskType t)` — `t` is not yet ready (a future input is
  unresolved); the backend re-attempts it later and is responsible for
  liveness (deadlock breaking). Bulk-sync: holder queue. WS: a global
  re-try deque / pending set.
* **Device** `void defer_free(void* p, uint32_t grace = 0)` — reclaim `p` after
  `grace` grace-periods (0 = "as soon as it is provably unreferenced"). 16-byte
  aligned pointer required. Bulk-sync: round-keyed free queue. WS: epoch-based
  reclamation.
* **Host** `void launch_tasks()` — run until all work drains, block, finalize
  futures. Same signature for every backend.
* **Host** `static E* generate_on_device(...)` / `static Builder builder()` /
  `static void free_on_device(E*)` — construction & teardown. The Builder's
  *parameter set* differs per backend (queue counts are bulk-sync-specific; WS
  takes `resident_blocks`, `deque_capacity`, etc.), so this is **not** part of
  the cross-backend concept — only `launch_tasks`, `submit`, `defer`,
  `defer_free` are.

### Renaming strategy (low-risk)

```cpp
// task_executor.cuh — unchanged class, add ONE alias:
template <typename Task = GpuTaskBase*, uint32_t BS = 256>
using BulkSyncExecutor = Executor<Task, BS>;
```

We deliberately **keep `Executor` as the primary name** and add
`BulkSyncExecutor` as the alias (not the reverse). Reason: every test wrapper,
example, and doc says `Executor<...>`; flipping the primary name would ripple
through dozens of `.cu` files we cannot compile-check here. The alias gives new
code a descriptive name to opt into; old code is untouched. A later cleanup pass
(post-merge, on a GPU host) can flip the default once the WS backend is proven.

### Hiding `round`

We do **not** remove `round` from the `run()` ABI in Phase 0 (it's in the task
vtable — changing it touches every task type and the devirtualized `run_fn_t`).
Instead:

* Document `round` as `epoch_token` semantics at the `ExecutorBackend` contract.
* Add `Context::epoch_token()` as a named accessor returning `round`, so new
  operation code reads `ctx.epoch_token()` instead of `ctx.round`. Old code
  keeps using `ctx.round`. Both compile.
* The WS backend's `submit(t, token)` simply ignores `token`'s value.

This means a backend swap requires **zero edits to operation `run()` bodies** —
they keep passing `ctx.round` (now semantically an opaque token) straight back
into `submit`, and the WS backend disregards it.

---

## Incremental refactor sequence (each = own commit)

1. **(this commit) Docs.** `executor-backend-seam.md` + `work-stealing-executor.md`.
2. **Add `executor_backend.cuh`** with the concept + SFINAE detectors + the
   `BulkSyncExecutor` alias. Add `static_assert(ExecutorBackend<Executor<>>)` in
   that header to prove the current executor satisfies the concept. No behavior
   change. *(Phase 0 — Step 2 deliverable.)*
3. **Add `Context::epoch_token()`** accessor (returns `round`) and document the
   opaque-token convention. Non-breaking; `round` stays.
4. *(later, GPU host)* Migrate operation `run()` bodies to `ctx.epoch_token()`
   mechanically; verify byte-identical PTX.
5. *(later)* Introduce `WorkStealingExecutor` (skeleton in Step 3) satisfying
   `ExecutorBackend`; bring up behind a test wrapper.

## Risks / unknowns for the seam

* `round` is in the **task vtable ABI** (`task_base.cuh:96`) and the
  devirtualized `run_fn_t` (`task_base.cuh:74`). Phase 0 keeps it. If a future
  phase wants to remove it, every concrete task `run()` and every
  `*_tasks_kernel` launch must change in lockstep — large, must be a dedicated
  GPU-verified commit.
* Concept must be checked carefully against nvcc 12.4 — the SFINAE detectors
  avoid `requires{ T::f(); }` per the known requires-expression miscompile, but
  `static_assert(ExecutorBackend<...>)` instantiation timing should be verified
  on the cluster.
* `Builder` parameter sets diverge per backend; the concept intentionally
  excludes construction. Tests pick the concrete builder.
</content>
