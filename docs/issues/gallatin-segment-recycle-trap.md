# Gallatin segment-recycle trap under heavy concurrent alloc/free churn

**Status:** Open. Currently worked around by gating the
`AggregateConcatTask` spawn path off (`AGG_INLINE_CONCAT_THRESHOLD = ~uint64_t{0}` in
`include/andes/core/det_aggregate_join.cuh`).

**Repro repo:** `/Users/hunter/work/projects/andes_extensions/det_aggregate/andes`
**Gallatin source:** `/Users/hunter/work/projects/gallatin`
**Branch:** `deterministic-aggregate`
**Cluster:** `d4067` / `SaltSystemsLab` / sm_120 / CUDA 12.8
**First seen at commit:** `d7e8f96` (Phase 3e parallel concat task introduction)


## TL;DR

Gallatin appears to recycle a segment that still holds a live small allocation when
many small allocs and frees are issued concurrently across many CUDA threads within
one kernel. By the time a *later* kernel attempts to `global_free` the (still-supposed-
to-be-live) pointer, the segment's `tree_id` has been reset to `~0u` and gallatin's
`free()` traps at the `tree_id > num_trees` check (gallatin.cuh:1430).

Inline-cascade paths in `deterministic_aggregate` happen to be unaffected because the
allocation, its inclusion in a parent slot, and the eventual free all happen in the
same kernel — the buffer is touched continuously and the segment never appears free
enough to recycle. The spawned-task path crosses a kernel boundary between "alive"
state and "freed by spawn task" state; that's where the race becomes visible.


## Repro

1. **Enable the spawn path.** Edit `include/andes/core/det_aggregate_join.cuh` and
   change `AGG_INLINE_CONCAT_THRESHOLD` from `~uint64_t{0}` back to `1024u`.

2. **Build Release** (Debug masks it — the kernel times stretch out enough that
   gallatin's recycle window doesn't open):

   ```
   cd build_release        # or rebuild Release from scratch
   cmake --build . --parallel $(nproc) --target deterministic_aggregate_perf_tests
   ```

3. **Run the failing benchmark:**

   ```
   ./correctness_tests/deterministic_aggregate_perf_tests --gtest_filter='*LargeRoot'
   ```

   Expected: `Future not finalized — call launch_tasks() before get()` after an
   illegal memory access.

4. **Get the sanitizer trace** (this is the diagnostic gold):

   ```
   compute-sanitizer --tool memcheck --error-exitcode=0 --print-limit 10 \
       ./correctness_tests/deterministic_aggregate_perf_tests --gtest_filter='*LargeRoot'
   ```

The smaller `LargeScaleRecurse` correctness test (N=1024 outer FOR_EACH × depth=1
single-subtask recurse) **does** spawn `AggregateConcatTask` and works. The
difference is cascade depth and thus per-tree alloc/free churn (D=1: ~2 small allocs
per tree; D=12: ~12 small allocs per tree, all in the same kernel).


## Sanitizer trace (the smoking gun)

```
========= Trace/breakpoint trap
=========     at gallatin::allocators::Gallatin<...>::free(void *)+0xba340 in gallatin.cuh:1450
=========     by thread (1,0,0) in block (0,0,0)
=========         Device Frame: andes::_andes_raw_free(void *)+0x27180 in global_allocator.cuh:314
=========         Device Frame: andes::global_free(void *, const char *, int)+0x27110 in global_allocator.cuh:562
=========         Device Frame: andes::AggregateConcatTask<int, ...>::run(...)+0x27110 in det_aggregate_join.cuh:412
```

A trap fires for every odd-indexed thread (1, 3, 5, 7, …) of the spawned task's
single block. Odd threads, in our stride-2 root-view layout, are exactly the ones
freeing **subtree-slot** buffers — i.e. the buffers that were produced by
`aggregate_chain_concat` at the FOR_EACH-child level, which is the deepest concat
allocation in the inline cascade.

(The `gallatin.cuh:1450` line in the trace is the next-instruction PC after the
inlined `asm volatile("trap;")` at gallatin.cuh:1430. The actual trap condition is
the `if (tree_id > num_trees)` block immediately above 1430.)


## Why we believe it's a gallatin-side concurrency issue

Inside gallatin, `tree_id == ~0u` ("segment is unowned / free") is set only by
`memory_table::reset_tree_id`, which is called from two sites:

1. `gallatin.cuh:1731` — at the tail of an ordinary `free()` *iff*
   `table->finish_freeing_block(segment, num_blocks)` returns true. That helper
   atomicAdds segment `active_counts` and CASes from `num_blocks-1 → -1` when the
   block-level free counter shows every block in the segment is empty.
2. `gallatin.cuh:1309` — from `submit_segment_for_free`, the explicit
   large-allocation path.

For our scenario, only path (1) is in play (small `LeafContrib<int>` allocations,
each ≤ 48 B).

We trace the lifetime of the offending buffer:

- Inside `aggregate_chain_concat` (`include/andes/core/det_aggregate_join.cuh:64`),
  thread X allocates `buf_chain_12 = global_malloc(12 * sizeof(int))`.
- The function then walks chunks, `global_free`s each chunk's `slot.data`,
  `global_free`s each chunk. **Important: these freed pointers are different
  allocations from `buf_chain_12`, but they live in the same gallatin small-alloc
  tree as `buf_chain_12` and almost certainly in the same segment** (the cascade
  allocates and frees many small bufs back-to-back).
- The function returns `LeafContrib{buf_chain_12, 12}`, which the cascade caller
  writes into the root DetAggregateView's subtree slot.
- The cascade thread then proceeds upward; when the root view's pending drains it
  spawns an `AggregateConcatTask` and the kernel ends.
- A second kernel launches the spawned task. Its block of 256 threads reads each
  root-view slot's `data` and copies its 1 (body) or 12 (subtree) elements out, then
  calls `global_free(s.data)`. For odd threads (subtree slots) the free traps.

We have manually walked our cascade and chain-concat code top to bottom and
confirmed:

- Every `LeafContrib` slot written maintains the invariant `data != nullptr iff count > 0`.
- The only paths that free a slot's `data` are the cascade's own per-level concat
  (which then writes a *new* buffer into the parent slot) and the
  `AggregateConcatTask` itself. There is no double-free path in our code we can find.
- For each chain, exactly one thread drains it (whichever atomic-subs the chain's
  pending counter to zero) — verified by trace.

Yet the trap happens 100% reliably at LargeRoot scale and 0% at LargeScaleRecurse
scale. The structural difference is the volume of concurrent small allocs and frees
per gallatin segment between the chain_concat allocation and the eventual
spawned-task free.

Our strongest hypothesis: in
`finish_freeing_block` / `reserve_segment_slot` (memory_table.cuh:1158, :1226), the
block-level reference counting has a race window under heavy concurrent
alloc-then-immediate-free traffic where a *new* allocation can be miscounted as
already-freed, causing `active_counts[segment]` to reach `num_blocks-2` while there
is still a live allocation in that segment. The next free in the segment then
succeeds the CAS to `-1`, the segment is removed, `reset_tree_id` makes
`chunk_ids[segment] = ~0u`, and any later attempt to free the still-live pointer
traps.

We did not find a smoking gun inside gallatin itself, but the symptom is
characteristic of a counter race in
`memory_table::reserve_segment_slot` ↔ `finish_freeing_block` (or the block-level
ref-count path that feeds them).


## What we tried

| Hypothesis / fix attempt | Outcome |
|---|---|
| Re-enable spawn with threshold = 1024 | Reliable trap at LargeRoot N=1024 D=12; passes at N=1024 D=1 |
| Move slot-data frees from Phase 1 (multi-threaded) to Phase 2 (single-threaded) in `AggregateConcatTask::run` | Now the *smaller* LargeScaleRecurse case fails too — shifting timing relative to the rest of the kernel changes which segments hit the recycle race |
| Inline cascade only (spawn fully disabled) | Always clean. Confirms the inline path doesn't expose the race; the parallel-task spawn does |
| `compute-sanitizer --tool memcheck` | Identifies the trap site (gallatin free at `tree_id > num_trees`) but no other memcheck-level errors before that |
| Inspected our slot-write / slot-free paths repeatedly | Found no double-free, no off-by-one. The pointer that traps is the exact pointer `aggregate_chain_concat` returned, with no intervening free from our code |


## What we'd like fixed

A gallatin small-alloc tree that is safe under O(10K) concurrent
alloc-then-free events in one kernel, where some of those allocations outlive the
kernel and are freed in a later kernel. Specifically:

- An allocation returned from `gallatin::malloc()` must remain freeable until the
  caller calls `gallatin::free()` on it, even if every *other* allocation in the
  same segment has been freed in the meantime.
- The fix should not require external synchronization beyond what Andes already
  does (a `__threadfence()` after writing a slot and before atomicSub'ing the
  pending counter).


## Acceptance criterion

Re-enabling the spawn path in Andes (`AGG_INLINE_CONCAT_THRESHOLD = 1024u`) and
running:

```
cd build_release && cmake --build . --parallel $(nproc) --target all_tests
./correctness_tests/deterministic_aggregate_tests              # 12/12 PASS
./correctness_tests/deterministic_aggregate_perf_tests         # 3/3 PASS
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_tests
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_perf_tests
```

…must pass with 0 sanitizer errors. The Phase 1 perf benchmark
(`det_agg_for_each_1m`) is expected to jump from ~2.8 Melem/s to >50 Melem/s once
the spawn path is live (parallel CV-build), so a successful fix unlocks the next
big perf milestone for `deterministic_aggregate`.


## Pointers into the code

**Andes side** (read-only context; no change should be needed here):

| File | What's there |
|---|---|
| `include/andes/core/det_aggregate_join.cuh:64` | `aggregate_chain_concat` — allocates the buffer that later traps |
| `include/andes/core/det_aggregate_join.cuh:412` | `AggregateConcatTask::run` — the `global_free(s.data)` that traps |
| `include/andes/core/det_aggregate_view.cuh` | View / chain / chunk data structures |
| `include/andes/core/task.cuh:DETERMINISTIC_AGGREGATE handler` | Leaf-side chain-drain path (mirror of `aggregate_cascade_finalize`) |
| `correctness_tests/static_test_lib/det_agg_perf_wrapper.cu:test_det_agg_perf_large_root` | The failing benchmark |

**Gallatin side** (the likely site of the fix):

| File | What to look at |
|---|---|
| `allocators/gallatin.cuh:1660–1755` | The `free()` postlude — `reserve_segment_slot` → `finish_freeing_block` → `reset_tree_id`. The race window we suspect. |
| `allocators/memory_table.cuh:1158–1240` | `reserve_segment_slot` and `finish_freeing_block`. The `active_counts` CAS at :1232 is the gate that decides whether to recycle. |
| `allocators/memory_table.cuh:847` | `reset_tree_id` — the operation that turns a live pointer's segment into `~0u`. |
| `allocators/block.cuh` | Block-level allocation / free counters — the layer below `active_counts`. If a block is mistakenly marked free with a live alloc still inside, that propagates upward into the segment counter. |


## Why I'm filing this now

We hit this while validating perf for `deterministic_aggregate`'s Phase 3e
(parallel cascade). The inline cascade — which is the only currently-shipping
path — is unaffected, so this is not blocking correctness. It is, however,
blocking the bigger Phase 1 / Phase 3 perf win (we estimate 20–50× on the 1M-leaf
benchmark) that re-enabling the spawn would unlock.

Happy to provide repro-host access, sanitizer traces with `--print-limit` raised,
or to run targeted diagnostics inside gallatin if helpful.
