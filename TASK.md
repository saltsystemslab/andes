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
