# Work-Stealing Executor

> Status: design. Target backend for the `feat/work-stealing` track, dropped in
> behind the `ExecutorBackend` seam (see `executor-backend-seam.md`).

## Why

Today's `Executor` (renamed `BulkSyncExecutor`) is bulk-synchronous and
**level-synchronous**: each round, the controller (`executor_main_kernel`,
`<<<1,128>>>`) launches one `process_tasks_kernel` per non-empty queue bucket,
tail-launches the next round, and terminates when no kernel launched and the
holder/free queues are empty (`task_executor.cuh:497–780`). This has two costs:

1. **Round barriers.** Every level is a global barrier — the GPU drains a level
   before the next launches. Irregular / skewed task graphs (BFS frontiers,
   recursion with uneven fan-out) leave SMs idle waiting on stragglers.
2. **Launch overhead.** Each round is multiple CDP2 kernel launches; deep flows
   (many rounds) pay launch latency per level.

A **persistent-megakernel work-stealing** executor keeps a fixed pool of
resident worker blocks alive for the whole flow, each pulling tasks from its own
deque and stealing from others when idle. No round barriers, one launch.

## Topology

* Launch one persistent kernel: `ws_megakernel<<<R, ExecutorBlockSize>>>` where
  `R ≈ 2 × num_SMs` (oversubscribe slightly so a blocked/stealing block doesn't
  idle an SM). `R` is `min(2*num_SMs, occupancy_limit)` — occupancy is the main
  risk (see § Occupancy).
* **One CUDA block = one logical worker.** This matches the existing
  block-collective task model: in `process_tasks_kernel` a task already runs on
  `block_size` threads (`task_executor.cuh:92–108`, the
  `logical_tid`/`block_id` split). The WS worker reproduces that mapping: the
  block's `block_size` threads cooperate to run one task; the **leader**
  (`threadIdx.x == 0`) manages the deque and broadcasts the popped task pointer
  through shared memory; the whole block then runs `task->run(...)`.

```
ws_megakernel(WS* ws):
  smem: shared Task s_task; shared int s_have_work;
  worker_id = blockIdx.x
  loop:
    if (leader):
      t = deque[worker_id].pop_bottom()        // owner LIFO
      if (t == nullptr) t = steal_random()      // thief FIFO from a victim
      s_task = t; s_have_work = (t != nullptr)
    __syncthreads()
    if (s_have_work):
      run_task_block_collective(s_task)          // all block_size threads
      // children pushed during run() land in deque[worker_id] (bottom)
    else:
      if (termination_reached()) break
      backoff()                                  // then retry steal
    __syncthreads()
```

## Per-worker Chase-Lev deque

Standard Chase-Lev work-stealing deque, one per worker, holding the **same
`GpuTaskBase*` pointers** the queues hold today.

* **Owner** (the worker block's leader) pushes/pops the **bottom** (LIFO). Push
  = `submit` from a task running on this block. Pop = grab next work.
* **Thieves** (other workers' leaders) steal from the **top** (FIFO). Reduces
  contention with the owner and tends to steal older/larger subtrees.
* Backing store: a fixed-capacity circular buffer per deque (`deque_capacity`,
  a builder param). Growth is hard on-device; instead, **overflow spills to a
  shared global MPMC fallback queue** (a single `MultiQueue`-like structure) so
  a deque-full push never drops a task. The fallback is also where the host seed
  task and any cross-worker rebalancing lands.
* Memory order: `push_bottom` uses release on the `bottom` store; `steal` uses
  acquire on `top` then a CAS on `top`; `pop_bottom` does the classic
  bottom-decrement + fence + reread-top + CAS-on-last-element dance. On GPU we
  use `__threadfence()` (device scope) for the fences and `atomicCAS` for the
  top CAS. **Single-element race** (owner pop vs thief steal contending for the
  last item) is resolved by the CAS on `top` exactly as in the CPU algorithm —
  the loser sees the CAS fail and treats the deque as empty.

The deque is **leader-only**: only `threadIdx.x == 0` of each block touches
`top`/`bottom`/the buffer. Intra-block the task pointer is broadcast via smem.
This keeps the deque a per-thread (per-leader) data structure and avoids
within-block contention entirely.

## Termination detection (the hard part)

Classic non-blocking termination has a **lost-task race**: a thief observes a
victim's deque empty *just before* the victim pushes a child, and if global
"work remaining" is tracked naively the system can declare termination while a
task is in flight.

Protocol (a hardened variant of the Herlihy-Shavit "outstanding work counter"):

* `atomic<uint64> outstanding_tasks` — incremented **before** a task pointer
  becomes visible in any deque, decremented **after** a task fully completes
  (after its `run()` returns *and* any children it pushed have already bumped
  the counter). Seed submission bumps it once.
* **Invariant: increment-before-publish.** When a running task spawns N
  children, it does `atomicAdd(&outstanding, N)` **before** pushing any child to
  the deque, and the parent's own decrement happens **after** all its pushes.
  This closes the thief-sees-empty race: if `outstanding > 0`, *some* deque
  provably has (or is about to have) a task, OR a task is mid-run and will
  decrement only after publishing its children. A thief seeing empty deques must
  re-check `outstanding` before concluding done.
* `atomic<int> idle_workers` — a worker increments this when it fails to find
  work (own deque empty + a full steal sweep failed), decrements when it finds
  work again. Termination is declared **only** when, observed atomically/in a
  stable window: `outstanding_tasks == 0 && idle_workers == R`. Because
  `outstanding` is decremented strictly after children are published, the
  `outstanding == 0` test is the authority; `idle_workers == R` is a cheap gate
  to avoid hammering the global counter.
* **Double-check on the empty path.** A worker that wants to go idle: (1) sweep
  all victims once; (2) if still empty, `atomicAdd(&idle_workers, 1)`; (3)
  re-read `outstanding`; if `> 0`, back out (`atomicSub(&idle_workers,1)`) and
  retry. This re-check after announcing idle is what prevents the
  declare-too-early race symmetric to the push race.
* **Deferred tasks** (future not ready): a deferred task counts as outstanding
  (it is still live work) until it is either resolved-and-resubmitted or
  cancelled. The deadlock-breaker from the bulk-sync model
  (`swap_and_drain_holder_queues` zero-progress cancel, `task_executor.cuh:216`)
  becomes: if `outstanding == deferred_count` AND a full pass over the deferred
  set made zero progress (no future resolved), every remaining deferred task is
  permanently blocked → cancel them all (propagate skip via
  `cancel_chain()`), which decrements `outstanding` to 0 and terminates.

## Memory reclamation WITHOUT rounds (epoch-based)

The round rotation `queues[(round+2)%3]` (read) / `(round+1)%3` (clean) /
`round%3` (accumulate) (`task_executor.cuh:1167–1276`) and the 4-bit
`rounds_remaining` defer-free counter (`task_executor.cuh:1213, 318`) both use
**the round as the unit of grace time**. With no rounds we replace this with
**epoch-based reclamation (EBR)**, the standard lock-free GC technique.

* Global `atomic<uint64> global_epoch`, bumped periodically (e.g. every time
  `idle_workers` first reaches a high-water mark, or every K completed tasks —
  bump cadence is a tuning knob, not correctness-critical as long as it advances
  while work continues).
* Each worker publishes a `local_epoch[worker_id]` = `global_epoch` when it
  *enters* a task (its "critical section"); writes `INACTIVE` (a sentinel, e.g.
  `~0ull`) when idle/stealing.
* `defer_free(p, grace)` does **not** free immediately. It stamps `p` with
  `retire_epoch = global_epoch + grace` and pushes it onto a **per-worker retire
  list** (sharded to avoid a global hot spot). `grace` (the old
  `rounds_remaining`) maps directly to an epoch delta — semantics
  "free no earlier than `grace` epochs from now" are preserved.
* A pointer at `retire_epoch = E` is safe to free once **every active worker's
  `local_epoch > E`** (no worker can still hold a reference acquired at or before
  E). Reclamation pass (run opportunistically by idle workers, or piggy-backed
  on epoch bumps) computes `safe_epoch = min over active workers of local_epoch`
  and frees every retired pointer with `retire_epoch < safe_epoch`.
* The 16-byte-alignment trick (low-4-bit counter) is **dropped**; the retire
  list stores `(ptr, retire_epoch)` pairs explicitly, so we no longer need the
  pointer to be free of low bits. (We keep `defer_free`'s alignment assert as a
  cheap sanity check but it is no longer load-bearing.)
* **Grace=0** ("free at end of this round" — the common case for per-leaf
  LocalVector / ConcurrentVector chunks) becomes "retire at current epoch; freed
  once all workers advance past it" — i.e. as soon as no worker can still be
  inside the task that retired it. Correct and strictly more precise than the
  round model (which over-waits to the round boundary).

This removes the entire `free_queue` / `drain_free_queue` / `swap_and_drain_free_queues`
machinery and the round-keyed encoding.

## Oversized tasks (more threads than one block has)

Today an oversized single task (`threads_per_task > ExecutorBlockSize`) is
routed to `process_single_task_kernel` / the CDP2 `dispatch_large_tasks_kernel`
with a grid-stride loop (`task_executor.cuh:412, 445, 564`). The persistent
megakernel has *fixed* block geometry, so we cannot launch a bigger grid for one
task. Two options, both kept:

1. **Grid-stride within the worker block (default).** When a task's
   `n_threads_in_task * block_size` exceeds the worker block's thread count, the
   block runs the task's logical-thread range with a grid-stride loop over
   `logical_tid` (exactly the pattern `process_single_task_kernel` already uses
   internally, `task_executor.cuh:423`). The task body must already tolerate
   being mapped to fewer physical threads than logical threads — it does, since
   that kernel relies on it today.
2. **Spill to a CDP2 child launch for truly huge tasks.** For tasks above a
   threshold (the existing `ANDES_LARGE_TASK_THRESHOLD`), the leader fires a
   fire-and-forget child kernel (`process_single_task_kernel`) just like the
   bulk-sync path, and treats the task as "in flight" against `outstanding`
   until the child signals completion (an atomic the child decrements). This
   reuses proven code for the rare giant-task case and keeps the megakernel
   blocks free to steal.

## Determinism audit

`deterministic_reduce` / `deterministic_aggregate` must produce identical
results regardless of execution order. They already key off **structural**
indices, NOT execution order — confirmed:

* The det view slot is `det_view_slot_idx + my_tid * SLOTS_PER_CHILD`
  (`task_path.cuh:450`), i.e. **derived from `my_tid`/spawn structure**, set by
  the parent when it spawns the child. `my_tid` is the logical task id
  (`logical_tid` from the thread mapping, `task_executor.cuh:102`), which is a
  *structural* function of the for_each / spawn index — **not** a spawn-time
  `atomicAdd`. ✅ survives WS.
* Hyperreducer subtask slots (`ctx.subtask`, `det_subtask_count`,
  `det_subtask_chain`, `task_path.cuh:435–490`) reserve slots in a chunked
  `SubtreeChain` by **per-tid call index**, propagated parent→child on the
  continuation task (`task_path.cuh:448–452`). The fold order is fixed by the
  chain link order, which is the call order *within a single body* (sequential,
  deterministic), not the inter-task execution order. ✅ survives WS.

**Hazard to flag:** anywhere a *slot / output index* is obtained from a
spawn-time `atomicAdd` would be order-dependent and would break determinism
under WS (and arguably already differs run-to-run under bulk-sync, but the
round structure masks it). The audit must grep for `atomicAdd` feeding a *slot
index* (as opposed to a *count*) in the det paths:

* `ConcurrentVector::push` returns an atomic-bumped index — **fine for plain
  `aggregate`** (unordered by contract) but **must not** be the index a
  `deterministic_aggregate` element is keyed by. Today det_aggregate projects to
  `ConcurrentVector<element_type>*` and orders via the `DetView` slot
  (structural), not the push index — verify this holds (`det_aggregate_view.cuh`,
  `det_aggregate_join.cuh`) when WS lands. Flagged for the bring-up test.
* Any future operator that does `idx = atomicAdd(&counter, 1); out[idx] = ...`
  for a *deterministic* result is a determinism bug under WS. Add a lint note.

**Net:** determinism is preserved **iff** child slot indices remain
parent-assigned/structural. The current code satisfies this; the WS bring-up
test suite must include the existing `deterministic_reduce` /
`deterministic_aggregate` correctness tests run under the WS backend and
diff against the bulk-sync results.

## Occupancy tradeoff (the headline risk)

The megakernel's per-block resource footprint is the **union of every task
type's** register + shared-memory needs, because any block may run any task.
Today each `process_tasks_kernel<Executor>` is specialized and the compiler
sizes registers per step. A single megakernel that dispatches *all* operations
(transform/filter/reduce/aggregate/subflow/while/recurse/wave/frontier) through
the existing virtual `run()` / devirtualized `run_direct` may have a high
register count, capping resident blocks and thus `R`. If `R` is forced below
`~num_SMs`, we lose the parallelism the round model got from large per-step
grids.

Mitigations to evaluate (measure first):

* `__launch_bounds__` on the megakernel to cap registers (spills to local mem —
  measure the tradeoff).
* Dispatch through `run_direct` function pointers (already exist,
  `task_base.cuh:74`) so the megakernel body stays small and the heavy per-op
  code lives in separately-compiled functions, limiting the megakernel's own
  register pressure.
* Keep the CDP2 child-launch escape hatch (oversized-task option 2) for
  register-heavy ops, so the megakernel only handles light tasks resident and
  spawns the rest.

**This is the primary thing to benchmark in Phase 2.** If occupancy tanks, WS
may only win on irregular/skewed workloads and lose on regular bulk ones — in
which case it becomes an opt-in backend, not the default.

## Phased plan

* **Phase 0 — Seam.** `ExecutorBackend` concept, `BulkSyncExecutor` alias,
  `epoch_token` convention. No behavior change. (Done as Step 2 of this track.)
* **Phase 1 — Intra-round stealing (low risk).** *Keep* rounds, reclamation, and
  termination exactly as today. Inside `process_tasks_kernel`, add a
  block-level work-stealing layer: idle blocks steal **task indices** from busy
  blocks within the *same* round's queue, instead of each block being statically
  assigned `task_id = tid / threads_per_task`. A shared per-queue
  `atomic<uint64> next_task` cursor + per-block local batches turns the static
  mapping into dynamic self-scheduling. This attacks intra-level skew (the most
  common case) without touching the reclamation or termination model — fully
  reversible, testable against existing suites. **Recommended first
  implementation step after the seam.**
* **Phase 2 — Persistent megakernel WS.** Full design above: persistent blocks,
  Chase-Lev deques, EBR, non-blocking termination. High risk (occupancy,
  termination correctness, deque correctness). Bring up behind a test wrapper;
  diff every correctness test against the bulk-sync backend.

## Open questions / unknowns for bring-up

1. Megakernel occupancy with the union footprint — measure `R` achievable.
2. Chase-Lev correctness on GPU memory model — the single-element CAS race and
   fence placement need a stress test (many tiny tasks, all workers stealing).
3. Termination protocol under deferred tasks + the zero-progress deadlock
   breaker — does the EBR `outstanding == deferred` cancel path compose with
   future resolution? Needs the while_loop / subflow / device_subflow tests.
4. EBR grace mapping for `defer_free(grace>0)` callers (any exist? grep shows
   most use grace=0) — confirm no caller relies on the *exact* round count vs an
   epoch count.
5. Fallback global queue contention when deques overflow — sizing
   `deque_capacity` so spill is rare.

## Known limitations (WS backend, as of 2026-06-23)

- **`deterministic_aggregate` nested at ~25M (`ForEach24MDetNested`) fails on the
  WS backend** with a launch failure. ROOT CAUSE: the workload's peak concurrent
  live entries overflow the intake/spill rings; the resulting `andes_assert`
  ("ring full") then crashes *secondarily* because firing the assert allocates
  its error string via `global_malloc` on the already-near-full 80 GB Gallatin
  pool → generic "unspecified launch failure" with no message (use
  compute-sanitizer memcheck to surface the real assert text). A 64M-entry intake
  overflowing on a 25M-leaf workload points to a **non-recycling / accounting
  issue** (wide-desc or spill entries not reclaimed as fast as produced), not a
  true capacity need — needs its own audit of wide-desc `advance_past` /
  spill-drain reclamation. `1aa944b` made the wide-desc intake-full path degrade
  to class-0 instead of asserting, but the overflow then moves to the spill ring
  (same fatal-assert-under-full-pool pattern), so this is **only partially
  mitigated**. THIS IS WS-BACKEND-SPECIFIC: the same `ForEach24MDetNested`
  workload passes on the bulk-sync (production) executor. Tracked as a WS bug, not
  a general Andes/det-aggregate bug. Distinct from (and exposed by fixing) the
  intake TOCTOU misaligned-address bug fixed in `d53492e`.
- General hazard this surfaced: under a near-full Gallatin pool, ANY device
  `andes_assert` can crash secondarily (its string-malloc faults), masking the
  real message. Prefer non-fatal degradation / backpressure over `andes_assert`
  on WS capacity-overflow paths.

## Performance characterization & decision (2026-06-25)

**Status: WS is correct and tuned for latency, but NOT competitive on throughput.
It stays an opt-in/experimental backend on this branch; the bulk-sync `Executor`
remains the default. Do not promote WS to the default/"final" version as-is.**

What WS *wins* on (verified, H200):
- Per-launch overhead: empty/trivial flow 2.57 ms → **0.12 ms**, now *below*
  bulk-sync's 0.16 ms (bitmap non-empty tree + O(1) drain gate + clock64
  successor-search).
- Large fused reduce: `for_each(1M)→transform→reduce` **0.156 ms vs bulk-sync
  0.174 ms** — WS wins, after the block-batched wide-run reduce (one commit/block
  instead of a per-element atomic).
- Correctness: the entire WS-swappable suite is green (28 targets / 329 tests),
  billion-scale `for_each`/aggregate/close correct, racecheck/memcheck clean.

What WS *loses* on — throughput-bound workloads (the structural wall):
- A/B on real benchmarks (`andes_bench_ws` clone = this branch's andes + a
  `-DBENCH_WS` executor switch in `tests/src/`): `fib(30)` WS 57 ms vs bulk-sync
  12 ms (**4.8×**); `n_queens N=15` WS 73 ms vs bulk-sync 7.3 ms (**~10×**);
  test-suite `ForEachNestedBillion` **2.9×**, `AggregateBillion` **2.0×**. No
  tested workload ran faster on WS.

ROOT CAUSE (ground-truth, `cuobjdump --dump-resource-usage`): the persistent
`ws_megakernel` uses **180 registers** (`STACK:UNKNOWN` — forced by the indirect
`task->run` dispatch), so `cudaOccupancyMaxActiveBlocksPerMultiprocessor` caps it
at **1 block/SM (~12.5% occupancy)** on H200. Bulk-sync's lean per-round kernels
reach far higher occupancy and hide memory latency the megakernel cannot. This is
the entire throughput gap, and it is structural — proven to resist every cheap
lever: `-maxrregcount`/`__launch_bounds__` deadlock or spill the 1e9-call hot
path; `__noinline__` on the run helpers / `find_work_bulk` / `drain_pending`
leaves `numRegs` unchanged at 180. `FlowTask::run()` is already lean (~50 regs,
all det-reduce/det-aggregate/embedded machinery is `if constexpr`-guarded out for
plain `for_each`), so reducing it would help bulk-sync's per-call cost but would
NOT move the WS occupancy floor (run() is a separate ABI callee, not inlined).

The only remaining lever is a **major megakernel rewrite** (split the wave-loop
state machine; constrain/devirtualize the dispatch enough to drop the conservative
180-reg allocation below 128 → 2 blocks/SM co-resident for real). High effort,
high risk, uncertain it reaches the threshold. Deferred unless billion-flat /
recursion throughput on WS becomes a hard requirement. Until then WS is the
latency / (future) irregular-load backend, kept on this branch, not merged.
</content>
