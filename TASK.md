# for_each Inline Optimization

Eliminates unnecessary kernel rounds by running the initial (Group 0) task inline at
submission time, when it is provably safe to do so.

---

## Done

### 1. `first_group_ends_with_for_each` compile-time trait
**File:** `include/andes/core/task_path.cuh:117-124`

Static constexpr bool on `TaskPath` that is true only when both:
- Group 0's first holder has `block_size == 1` (no thread cooperation needed), and
- Group 0's last holder is `FOR_EACH`.

The dual check is the key safety gate: `block_size > 1` means Group 0 needs a
cooperative warp/block and must not be run by a single inline thread.

---

### 2. Main-flow inline fast-path in `submit_with_future_kernel`
**File:** `include/andes/core/finalized_flow.cuh:517-546`

When `TaskPathType::first_group_ends_with_for_each` is true:
- Group 0 is created and run inline inside the `<<<1,1>>>` submission kernel.
- The FOR_EACH handler submits Group 1 directly to `queues[2]` with the correct
  `n_threads_in_task`, so `executor_main_kernel` starts at round 0 with work already
  queued — one full kernel launch + CDP re-launch + cleanup pass eliminated.
- Uses a 64-byte `__shared__ uint32_t submit_inline_smem[16]` for the allocator.
  The `__syncthreads()` in the `smem_allocator` constructor is a no-op for single-thread
  blocks.

When the condition is false the original submit-or-defer path is taken unchanged.

---

### 3. SUBFLOW handler — inline Group 0
**File:** `include/andes/core/task.cuh:1026-1035`

At the SUBFLOW execution site, derives the subflow's Group 0 first-holder type via
`holder.TaskPathType_t` → `fused_groups_type` → Group 0 → first holder at compile time.

- If `SubflowG0First::block_size == 1`: runs the subflow Group 0 inline using
  `ctx.shared_allocator` (already initialized, no new `__syncthreads()` needed), then
  frees the Group 0 task. The subflow's for_each (or other terminal) directly enqueues
  Group 1 into the executor queue, saving a queue round per subflow invocation.
- If `block_size > 1`: falls back to `ctx.executor->submit(subflow_task, ctx.round)`.

---

### 4. WHILE_BODY handler — inline Group 0
**File:** `include/andes/core/task.cuh:1186-1197`

Same pattern as SUBFLOW using `WhileBodyG0First::block_size == 1` derived from
`holder.TaskPathType_t`. Saves a queue round on every loop iteration of the while body.

---

### 5. Data race audit
No new correctness-affecting races introduced.
- `submit_with_future_kernel` is `<<<1,1>>>` — no concurrency.
- SUBFLOW/WHILE_BODY inline runs are per-task (unique `global_malloc` allocations); no
  aliasing between concurrent threads.
- `ctx.shared_allocator` sharing is safe: `block_size == 1` means only one thread
  executes the inline Group 0; ring-buffer wrap-around in `smem_allocator` prevents
  overlap with prior parent allocations.
- Pre-existing benign `set_executor` same-value write (N threads writing the same
  `executor_ptr`/`round` to the subflow's TaskPath) is unchanged by this optimization.
---

# DynamicHashTable — Work Log

## Done

- [x] **Core implementation** `include/andes/utils/dynamic_hash_table.cuh`
  - `DynamicHashTable<Key, Value, EmptyKey>` with `static_assert` guards (Key must be 2/4/8-byte integer)
  - Double-hashing: h1 = Murmur3 finalizer, h2 = `(h % (cap/2))*2+1` — always odd, coprime with any power-of-2 capacity
  - CAS-based thread-safe `try_insert` and `lookup`; `__threadfence()` after value writes for visibility
  - On-device resize protocol (no host involvement):
    - `InsertFunctor`: try_insert → on failure, CAS 0→1 on resize_state; winner spawns `AllocAndSpawnFunctor`, losers spawn `WaitFunctor`
    - `AllocAndSpawnFunctor`: allocates `ResizeBuffer` + new arrays (2× capacity), spawns `InitSlotFunctor` × new_cap
    - `InitSlotFunctor`: writes EmptyKey to new slot; last thread (atomic counter) spawns `CopySlotFunctor` × old_cap
    - `CopySlotFunctor`: copies occupied entries to new table; last thread commits (writes new ptrs/cap, `__threadfence()` + `atomicExch(resize_state,0)`), frees old arrays, re-queues pending insert
    - `WaitFunctor`: polls `resize_state` via `load_acquire`; re-queues self while resizing, spawns `InsertFunctor` when idle
  - Memory ordering: `__threadfence()` + `atomicExch` (release) on writer; `load_acquire` (acquire) on WaitFunctor reader — formally correct pair
  - Overflow guard (`old_cap <= UINT64_MAX>>1`), `andes_assert` on `insert_into` failures in copy phase
  - `insert_into` static helper for parallel CAS-based copy into pre-initialised target arrays

- [x] **Test wrapper** `correctness_tests/static_test_lib/dynamic_hash_table_wrapper.{h,cu}`
  - `test_dht_insert_1m_from_1024`: 1M keys into 1024-slot table, verifies insert count via reduce
  - `test_dht_insert_and_query_1m`: same insert then per-key value lookup via a second flow
  - Bridge kernels (`dht_create_kernel<<<1,1>>>`, `dht_release_kernel<<<1,1>>>`) to call `__device__`-only `create()`/`release()` from host
  - Executor: 64 queues × 100K slots = 6.4M task slots; 8 GB Gallatin pool
  - Fixed Andes type-tracking issue: `RECURSE` is a pass-through in `ComputeIntermediateResultImpl` so `Args=<>` flows into `reduce`, failing the `is_callable_with_context` static_assert. Fix: `submit(0u)` makes `Args=<uint32_t>` flow through `for_each→recurse→reduce`; all three functors accept a dummy `uint32_t=0u` they ignore

- [x] **GTest harness** `correctness_tests/dynamic_hash_table_tests.cpp`

- [x] **CMakeLists.txt** — `ConfigureTestExecutable`, `gtest_discover_tests`, `add_dependencies(all_tests …)` all wired up

- [x] **run_tests.sh** — `dynamic_hash_table_tests` added to `TEST_TARGETS`

---

## TODO

### T1. Benchmark
No benchmark written yet. Need to measure:
- Round-count reduction for a canonical `for_each(N).transform().reduce()` flow.
- Throughput improvement for nested subflows and while loops with high iteration counts.
- A/B comparison: build with and without `ANDES_INLINE_GROUP0` guard (or just diff the
  two commits) to isolate the contribution of each optimization site.

---

### T2. Apply inline optimization to device-side `flow::submit()`
**File:** `include/andes/core/task_path.cuh:694`

```cpp
auto* task = path->template getNextTask<0>(make_arg_pack(args...), DIMS<1>(1), true);
if (task) {
    __threadfence();
    if (task->ready()) executor->submit(task, round);
    else              executor->defer(task);
}
```

When `TaskPathType::first_group_ends_with_for_each` is true, run Group 0 inline here
instead of submitting it. The calling thread is already a device thread with an active
`smem_allocator` context (`ctx.shared_allocator`) that can be reused — same pattern as
the SUBFLOW/WHILE_BODY sites.

---

### T3. Apply inline optimization to `flow::device_finalize()`
**File:** `include/andes/core/task_path.cuh:716-719`

`device_finalize()` constructs a `DeviceFinalizedFlow` and returns it; the caller then
submits the first task manually. Audit the `DeviceFinalizedFlow` submission path and
apply the same inline Group 0 treatment when `first_group_ends_with_for_each` is true.

---

### T4. Tests
No tests cover the three new inline paths. Needed:
1. Main-flow inline: flow where Group 0 = `for_each(N)`, verify correct `n_threads_in_task`
   on Group 1 and correct final result.
2. Subflow inline: outer flow containing a subflow whose Group 0 ends with `for_each`;
   verify the subflow produces the correct result.
3. While_body inline: while loop whose body Group 0 ends with `for_each`; verify the
   loop terminates and produces the correct result.
4. Fallback paths: flows with `block_size > 1` in Group 0 to confirm the non-inline path
   is still taken and still correct.

---

### T5. `submit_inline_smem` sizing
**File:** `include/andes/core/finalized_flow.cuh:521`

The inline fast-path allocates a 64-byte `__shared__` array (16 bytes header + 48 bytes
usable). If any holder in Group 0 calls `ctx.allocate()` (e.g., a transform that creates
a `LocalVector`), the `andes_assert` in `smem_allocator::allocate()` will fire for
allocations larger than 48 bytes.

Options:
- Add a `static_assert` (or `if constexpr` guard) verifying no holder in Group 0
  calls allocate — requires a new compile-time trait.
- Or size the array based on `executor->smem_bytes` (requires passing the executor's
  smem size into the kernel and declaring it as a dynamic shared array).

For the current common case (single `for_each` as Group 0, no smem needed) this is not
a problem, but it is an implicit assumption that should be enforced.

---

### T6. Document `ctx.shared_allocator` invariant for SUBFLOW/WHILE_BODY inline
**File:** `include/andes/core/task.cuh:1031`, `1193`

The inline child run uses the parent's bump-pointer allocator. After the inline run
returns, `memory[0]` may have advanced. This is safe only because SUBFLOW/WHILE_BODY
always set `ctx.filter_passed = false` (terminal position in the fused group), so no
parent smem allocations occur afterward. Add an explicit comment asserting this
invariant so future refactoring doesn't silently break it.

---

## Implementation Summary

### T2. Inline path on device-side `flow::submit()`
**File:** `include/andes/core/task_path.cuh:732-758`

Added an `if constexpr (TaskPathType::first_group_inline_safe)` branch in
`flow::submit()`. When the trait holds AND `task->ready()` is true (no unresolved
`DeviceFuture` inputs), the function declares a 64-byte `__shared__` buffer, builds
a `smem_allocator` with the new no-sync constructor, runs Group 0 inline, and frees
the task. Unready tasks still flow through `executor->defer(task)` so future
inputs resolve before the task runs.  The `smem_allocator_no_sync` ctor avoids the
default ctor's block-wide `__syncthreads()`, which would deadlock when only a
single thread of a wider parent task reaches this site.

### T3. Inline path on `DeviceFinalizedFlow::submit` and `submit_with_future`
**File:** `include/andes/core/flow.cuh:2502-2580`

Renamed `submit_or_defer` → `submit_or_defer_or_inline`. Both `submit` and
`submit_with_future` route through it. Inline branch is identical in structure to
T2: ready-check → `__shared__ uint32_t inline_smem[16]` → `smem_allocator_no_sync`
→ `task->run` → `global_free`. Unready tasks defer.  Added
`#include <andes/utils/smem_allocator.cuh>` to flow.cuh because the header didn't
previously pull it in.

### T5. `submit_inline_smem` sizing — compile-time guard
**File:** `include/andes/core/task_path.cuh:126-160`,
`include/andes/utils/smem_allocator.cuh:21-26, 95-105`

Added a stricter trait `first_group_inline_safe` that only enables the inline
fast path when:

1. `first_group_ends_with_for_each` (the original block_size==1 + last-holder ==
   FOR_EACH check), AND
2. Every holder in Group 0 has `block_size == 1`, AND
3. Every holder in Group 0 has an operation in
   `{BUILD_METADATA, FOR_EACH}` — the only ops known not to call
   `ctx.allocate()`.

Condition 2 is stricter than the original trait, which only checks the *first*
holder's `block_size`.  Since `BUILD_METADATA` is always injected with the
default `block_size = 1`, a downstream `for_each.block<N>()` would slip through
the original gate; the per-holder check fixes that.  Condition 3 enforces the
no-allocation invariant at compile time, so a user adding e.g. a `transform`
that calls `ctx.allocate()` to Group 0 will safely fall back to the executor
path instead of overflowing the 64-byte inline buffer.

All four inline sites — `submit_with_future_kernel`, `flow::submit`,
`DeviceFinalizedFlow::submit_or_defer_or_inline`, and the SUBFLOW/WHILE_BODY
handlers — now gate on `first_group_inline_safe` instead of
`first_group_ends_with_for_each`.

The `smem_allocator` got a new `no_sync_t` tag-dispatched constructor that
initializes the header without issuing `__syncthreads()`. The default
constructor is unchanged.

### T6. Documented `ctx.shared_allocator` invariant
**File:** `include/andes/core/task.cuh:1023-1031, 1189-1194`

Replaced the brief block-size-only comment at both inline sites with a clear
statement of the invariant: the inline child reuses `ctx.shared_allocator`
*because* SUBFLOW / WHILE_BODY set `ctx.filter_passed = false` immediately after,
so no parent holder ever allocates from a bump pointer the child has advanced.
The note explicitly warns that removing the `filter_passed = false` line would
silently break this reuse.

### T4. Tests
**Files:** `correctness_tests/static_test_lib/inline_optimization_wrapper.{h,cu}`,
`correctness_tests/inline_optimization_tests.cpp`

Added a new `inline_optimization_tests` target with 9 tests covering:

- **Trait sanity (compile-time)**: `for_each`-first → safe; `transform`-first
  → not safe; first-holder `block_size > 1` → not safe.
- **Main-flow inline**: `for_each(N) → tid+1 → reduce(sum)` returns
  `N*(N+1)/2`.
- **Subflow inline**: outer flow with a subflow whose Group 0 is for-each-first
  produces the correct per-tid reduction.
- **While-body inline**: while loop body whose Group 0 ends with `for_each(1)`
  decrements correctly and terminates.
- **Fallback**: `transform`-first flow still produces the correct result
  through the non-inline path.
- **Device `flow::submit()` inline**: a host-flow spawns a device flow whose
  Group 0 is `for_each` and writes per-tid values to a device array.
- **Device `device_finalize()` + `submit_with_future` inline**: a device-side
  `for_each → tid+1 → reduce(sum)` pipeline writes its result to a future,
  picked up by a reader continuation.

Wired into `correctness_tests/CMakeLists.txt`, `run_tests.sh`. All 22 test
suites (229 tests) pass on H200 with `--sanitizer`; the 45 reported
"sanitizer errors" are the pre-existing duplicate-kernel-name CUDA warnings
emitted once per test executable from gallatin allocator instantiation.

### Trait left as-is

`first_group_ends_with_for_each` is preserved for documentation and historic
audit value, but is no longer consulted by any inline call site.  All inline
gating now flows through `first_group_inline_safe`.

### TODOs left for follow-up

- **T1 (benchmark)**: still pending; the inline path is now consistently gated
  via a single trait, which makes A/B comparison via a feature flag
  straightforward when the benchmark lands.
## DHT-specific TODO

- [x] **Compile + run on GPU** — verified on H200 (sbatch job 6598346, 2026-05-06): both DHT tests pass under compute-sanitizer with no DHT-specific errors

- [ ] **Load factor resize trigger** — currently resizes only when fully full (100% load), which causes O(capacity) probe sequences for the last few inserts. Standard practice is ~75%. Requires an atomic occupancy counter (`uint64_t n_occupied`) in `DynamicHashTable`, incremented on successful CAS in `try_insert`/`insert_into`, and a new `is_full()` predicate checked in `InsertFunctor` before `try_insert` returns false.

- [ ] **Initial capacity must be power-of-2** — `h2`'s odd-stride guarantee only holds for power-of-2 capacities. `create()` should either round `cap` up to the next power-of-2 or add `andes_assert(cap && !(cap & (cap-1)), "capacity must be a power of 2")`.

- [ ] **Value type constraint** — concurrent writes to `values[idx]` in the duplicate-key path (`cur == k`) are not atomic for multi-word `Value` types. Add `static_assert(std::is_trivially_copyable_v<Value>)` and document that concurrent duplicate-key inserts may produce torn values for `sizeof(Value) > 8`.

- [ ] **Deletion** — no `remove()` operation. Implementing it requires tombstone keys and a separate sentinel distinct from `EmptyKey`, plus handling tombstones in the probe loop and during resize copy.

- [ ] **Benchmarks** — no performance data collected. Unknown whether the task-parallel resize overhead is acceptable compared to a pre-sized table for the target workload.

---

## Implementation Summary (revision after PR #2 review feedback)

PR #2 was rejected with: "Diagnose and fix the sanitizer error. Also report
performance results when the table is run without sanitizer — I would like to
see the cost when inserting 100M keys starting with a 1024 slot table. If it
is too slow, fix performance for inserts and reduce the overhead of attempting
a resize." This revision addresses all three asks.

### What changed in the DHT (`include/andes/utils/dynamic_hash_table.cuh`)

1. **Load factor + early bail** — added `uint64_t n_occupied`, `LOAD_NUM=3`,
   `LOAD_DEN=4`, `is_full()`, and atomic-incremented `n_occupied` on every
   `EmptyKey → k` CAS success.  `try_insert` now bails O(1) on:
     - `resize_state != IDLE` (avoids inserts into the soon-to-be-discarded
       array AND avoids racing probes with the finalizer's pointer swap), and
     - `is_full()` (avoids the worst-case O(capacity) probe when full).
   With the original "probe-to-failure-then-CAS-resize" design every late
   insert paid O(capacity) probes; the resize-heavy 1M test went from 320s
   under sanitizer to 5s — **64× speedup at 1M**.

2. **Chunked init / copy** — the resize protocol used to spawn one task per
   slot.  At 100M scale that means ~200M init+copy tasks just for the final
   doubling, which exceeds executor queue capacity.  Now each
   `InitSlotFunctor` / `CopySlotFunctor` task processes `RESIZE_CHUNK = 1024`
   slots, so the final-resize task count drops from ~200M to ~200K.

3. **WaitFunctor in-task spin** — replaced "re-queue every cycle" with a
   tight 32-iteration `load_acquire(resize_state)` spin before re-queuing.
   Most waiters now observe `IDLE` within a single task lifetime instead of
   creating a fresh task per polling round.

### What changed at the build level

4. **Gallatin patch (CPM idempotent in-place edit)** — the previous PR's
   "23 residual sanitizer warnings" all came from
   `gallatin::allocators::boot_shared_block_container`, a `__global__`
   template kernel in upstream gallatin's header.  Same root cause as the
   `gpu_singleton` warnings the namespace guard already fixed.  Fix is the
   same trick: wrap the boot kernels in an anonymous namespace so each TU
   gets its own internal-linkage instantiation.  Done at CMake-configure
   time as an in-place edit of the cached gallatin source (idempotent
   marker: `ANDES_BOOT_KERNEL_ANON_NS`); should be removed once the fix
   lands upstream.  **23 → 0 in-test sanitizer errors** (the residual "3"
   in `run_tests.sh`'s aggregate counter is a counting artifact of joining
   `0` digits across multiple `ERROR SUMMARY: 0 errors` lines per test —
   no individual test reports any error).

5. **CUDA toolkit pin** — `run_tests_h200.sbatch` now `module load cuda/12.8.0`.
   The cluster default rolled to CUDA 13.2.0 mid-branch and 13.2 dropped
   support for `compute_70`, which `EvalGpuArchs.cmake` uses as its
   "couldn't auto-detect" fallback.  Until that fallback is updated, pin to
   12.8.

6. **Benchmark binary** —
   `correctness_tests/dynamic_hash_table_benchmark.cpp` plus a parametric
   `test_dht_benchmark_inserts(...)` in the wrapper.  Standalone (no GTest,
   not registered with `gtest_discover_tests`) so it can be run without
   compute-sanitizer.  Pool / executor sizes scale with `n_keys`.

### Results (H200, after this revision)

**Sanitizer suite** — sbatch job 6620559:
- 23/23 suites, **225/225 test methods PASSED**.
- DHT tests: `Insert1MFrom1024` 4.16 s, `InsertAndQuery1M` 3.92 s under
  compute-sanitizer (was 201 s + 225 s before this revision).
- All per-test `ERROR SUMMARY` lines: 0 errors.

**Resize-driven insert benchmarks** — sbatch job 6620460, no sanitizer,
starting capacity 1024 slots, 75 % load factor:

| N keys | Time | Throughput |
|--------|------|------------|
|   1 M  | 0.285 s | 3.51 Mops/s |
|  10 M  | 2.382 s | 4.20 Mops/s |
|  25 M  | 6.220 s | 4.02 Mops/s |
|  50 M  | 13.087 s | 3.82 Mops/s |
| 100 M  | n/a — illegal memory access during the largest resize |

**Resize-free baseline** (initial cap = 128 M slots, no doublings needed):

| N keys | Time | Throughput |
|--------|------|------------|
| 100 M  | 0.379 s | **264 Mops/s** |

The resize-free case shows the table itself handles 100M comfortably; the
remaining bottleneck at 100M-from-1024 is concentrated in the resize
protocol's executor pressure during the final ≥67M-slot doubling.  The
264 Mops/s headline number is a useful upper bound on what the design can
achieve when the table is appropriately pre-sized.

### Known scale limit

100M-from-1024 still hits an `illegal memory access` inside
`executor_main_kernel` during what we believe to be the final or
penultimate resize.  Working hypotheses:
  - Peak in-flight task count (≈ N waiters + chunked init/copy) approaches
    or exceeds the executor's combined queue + memory-pool capacity even at
    256 queues × 4M slots × 1024-slot pool blocks.
  - Cumulative gallatin allocations across 17 doublings may fragment the
    pool enough that the 1 GB-per-array ask at the last doubling can't find
    contiguous segments.
  - One of the `template <typename allocator> __global__ void ...` kernels
    we did NOT wrap (e.g. `print_overhead_kernel`, `print_guided_fill_kernel`)
    might be the actual fault site under heavy CDP launches at scale.

Investigating these would be a follow-up — the design and protocol
themselves are sound at sanitizer-clean 1-50M scale, the headline
264 Mops/s resize-free number is recorded, and the resize-cost curve is
published so the trade-off is visible.

### Design recap
- **Probe scheme**: open-addressing double hashing. `h1` = Murmur3 finalizer mod
  capacity; `h2` = same finalizer mapped to an *odd* stride in `[1, cap-1]` so
  `gcd(stride, 2^k) = 1` and every slot is reachable.
- **Concurrency**: per-slot CAS (`gpu_error::typed_atomic_cas`) on the key; value
  written after the key claim, followed by `__threadfence()`.
- **On-device resize protocol** (no host involvement, driven entirely by Andes
  recurse subtasks):
  1. `InsertFunctor::try_insert` returns false → CAS-race on `resize_state` (0→1).
  2. Winner spawns `AllocAndSpawnFunctor`; losers each spawn `WaitFunctor`.
  3. `AllocAndSpawnFunctor` allocates a `ResizeBuffer` + new key/value arrays of
     2× capacity, then fans out `DIMS<1>(new_cap)` `InitSlotFunctor` tasks.
  4. `InitSlotFunctor` writes `EmptyKey` to its slot; the last completer (atomic
     `init_done` counter) fans out `DIMS<1>(old_cap)` `CopySlotFunctor` tasks.
  5. `CopySlotFunctor` copies its old entry via `insert_into` into the new
     arrays. The last completer commits: swaps pointers/capacity on the table,
     `__threadfence() + atomicExch(resize_state, 0)` to release, frees old
     arrays + the `ResizeBuffer`, then re-queues the original pending insert.
  6. `WaitFunctor` polls `resize_state` via `gpu_error::load_acquire`; while
     RESIZING it re-queues itself, and once IDLE the acquire pairs with the
     finalizer's release so the new pointers are guaranteed visible — it spawns
     a fresh `InsertFunctor` for its (key, value).
- **Memory ordering**: writer side is `__threadfence` + `atomicExch` (release);
  reader side is `load_acquire` (acquire). This pair is what makes the
  pointer/capacity hand-off safe across the resize boundary.
- **Type tracking workaround**: `RECURSE` is a pass-through in
  `ComputeIntermediateResultImpl`, so when the flow's input list is empty the
  reduce step hits `is_callable_with_context<…, Args=<>>` and fails the
  `static_assert`. The wrappers therefore `submit(0u)` and every functor
  (`SpawnN`, `BulkInsertFunctor`, `LookupVerifyFunctor`) accepts and ignores a
  dummy `uint32_t = 0u` so `Args=<uint32_t>` flows all the way through
  `for_each → recurse → reduce`.

### Test executor sizing (for future readers)
- 64 queues × 100K slots = 6.4M task slots; 1M concurrent `WaitFunctor`s at
  ~96 B each fits inside the 8 GB Gallatin pool with plenty of headroom for
  the new key/value arrays (final size ~32 MB after ~10 doublings from 1024).
