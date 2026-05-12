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
