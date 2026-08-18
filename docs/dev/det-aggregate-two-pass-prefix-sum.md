# det_aggregate two-pass redesign: prefix-sum offsets + parallel writes

**Status:** Proposed. Replaces the deferred-flatten cascade
(`det-aggregate-deferred-flatten.md` — landed at `46e7e35`, hits
12.86 Melem/s on the nested benchmark vs non-det's 807 Melem/s,
~63× behind).

## Problem with the current design

The deferred-flatten cascade is correct and ~38% faster than the
pre-redesign baseline. But on the realistic nested-for_each shape it
hits a hard ceiling around 13 Melem/s while non-deterministic
`.aggregate(...)` reaches 807 Melem/s on the identical pipeline.

Profile (estimated): the parallel `AggregateFinalizeTask` does
parallel walks across root slots, but **each thread walks its
subtree depth-first sequentially**. For 1024×1024×24, each of 256
threads walks ~24K leaves. The per-leaf work (memcpy 4 bytes,
global_free a 16-byte alloc) is small, but the sequential per-thread
walk is amplified by allocation pressure (~1M sub-view alloc/free in
the cascade) and gallatin contention.

Fundamentally: **each leaf is written by walking a tree from a root
slot, not by going directly to its known offset.** That's the gap.

## New design — write directly to offset

Three phases. Each phase is fully parallel; only the boundary between
them is synchronised.

### Phase 1 — TREE BUILD (cascade signals + per-leaf value store)

Largely the same shape as today's cascade, with two changes:

1. The cascade only **signals**: each leaf writes its scalar value
   (or per-leaf buffer for Phase 2) into the per-leaf slot, then
   atomicSubs the view's `pending`. Sub-view cascades atomicSub
   parent's `pending`. No tagged-pointer slot writes, no per-level
   data concat.

2. Each view tracks `subtree_leaf_count`, set via per-cascade-step
   atomicAdd: each leaf contributes 1 (or its leaf-count for the
   variable case); each child cascade contributes its
   subtree_leaf_count to parent before atomicSub on pending.

After root's pending reaches 0, the tree's `subtree_leaf_count`
field is final at every level, and per-leaf slots contain the
values.

### Phase 2 — OFFSET ASSIGNMENT (log-parallel top-down scan + write)

Spawned after root.pending == 0. Runs as a single Andes task with
**N_root_slots logical instances, TILE threads per block** (one block
per root subtree). Each block walks its subtree cooperatively using
block-level Blelloch exclusive scan at each level.

**Per-view parallel scan (span O(log K) for K slots):**

```
cooperative_scan(view):
    K = view.slot_count
    // each thread loads its slot's subtree_count
    smem[t] = view.slot[t].subtree_leaf_count           # or _elem_count
    // Blelloch upsweep + downsweep in shared memory
    smem ← exclusive_prefix_sum(smem)                   # O(log K) span
    // each thread now owns view.slot_offsets[t]
```

**Per-block recursive walk:**

```
walk_subtree_block(view, base_offset):
    cooperative_scan(view)                              # O(log K) span
    parallel for slot i in view.slots:
        slot_offset = base_offset + view.slot_offsets[i]
        if slot is leaf:
            out_buf[slot_offset] = slot.value           # direct write
        elif slot is sub_view:
            walk_subtree_block(sub_view, slot_offset)   # recurse, all
                                                        # threads in block
                                                        # descend together
```

**Per-level parallel across views:** at each tree depth, N_root_slots
blocks run in parallel — each handles its own root subtree
independently. No inter-block synchronisation needed.

**Total span:** O(D · log K) per block, where D = tree depth, K = max
fanout per view. For balanced trees with N leaves this is O(log N).

Stack usage for recursion: D frames per thread, bounded by user
pipeline depth (≤ 32 in practice). Andes already increases the CUDA
device stack limit for the cascade walk; same budget applies here.

Sub-view pointers are taken from the cascade's parent_view /
parent_chain links built during Phase 1. The walk doesn't allocate
any new metadata — it just reads `subtree_leaf_count` and slot
pointers off the existing tree.

### Phase 3 — bulk_init result CV (epilogue of Phase 2)

The writes themselves happen inside Phase 2 — each block writes its
subtree's leaves to `out_buf` directly at computed offsets, so by
the time Phase 2 completes, `out_buf[0..N-1]` holds the
deterministically-ordered output.

Thread 0 of block 0 (or a single deferred follow-up task) does the
epilogue: allocate the result ConcurrentVector, `bulk_init` from
`out_buf`, free the cascade tree's sub-view / chain allocations,
free `out_buf`, queue the EXTRACT_AGGREGATE_RESULT continuation.

We can either:
- (a) Have block 0 wait for all other blocks via grid-level sync
  (cooperative-groups grid sync), then run the epilogue. Limits to
  one kernel launch.
- (b) Spawn a follow-up Andes task after Phase 2 completes (via
  `executor->defer`). Adds one task hop but simpler.

Option (b) is simpler and aligns with how the existing finalize
task queues its continuation. Phase 2's last-block thread does the
defer.

## Implementation note — Andes task layout

- **Phase 1** is the existing cascade. Submit happens via
  `executor->submit(...)` from leaf bodies as today. The only addition
  is `atomicAdd(&parent.subtree_leaf_count, my_count)` paired with the
  existing `atomicSub(&parent.pending, 1)` at each cascade step.

- **Phase 2 + writes** is a new `AggregateScanWriteTask`, launched
  from the root cascade drainer:
  - `n_threads_in_task = N_root_slots` (one logical instance per root
    slot — typically equals outer for_each fanout).
  - `block_size = TILE = 256`.
  - Each logical instance / block walks one root subtree
    cooperatively (`walk_subtree_block` as above).
  - Block-level shared-memory exclusive scan at each view.

- **Phase 3 epilogue** is queued via `executor->defer` by one block
  of Phase 2 after `__threadfence_system()`. Allocates result CV,
  bulk_inits from `out_buf`, sets `meta->vector`, frees tree, queues
  EXTRACT_AGGREGATE_RESULT.

## Variable-count case (Phase 2 — leaf returns LocalVector<T>*)

Same shape, but each leaf's `subtree_leaf_count` is the LocalVector
size (not always 1). Phase 2's prefix-sum uses
`subtree_elem_count` (sum of leaf element counts). Each leaf's
`dst_offset` is the cumulative sum of preceding leaf element counts.

The user instruction: **always require two-pass unless we can prove
size a priori, which is very difficult**. So we don't try to short-
circuit Phase 1 by computing sizes statically — Phase 1 always runs
and produces both values and counts.

## What gets deleted

- `agg_walk_view` / `agg_walk_chain` / `agg_walk_and_copy`: replaced
  by Phase 3's flat-array iteration.
- Tagged-pointer slot encoding (AGG_TAG_VIEW / AGG_TAG_CHAIN /
  AGG_TAG_INLINE): no longer needed — slots just hold per-leaf
  values, and tree structure is preserved via parent/chain pointers
  for the Phase 2 offset walk only.
- `AggregateFinalizeTask`: replaced by `AggregateOffsetTask` +
  `AggregateParallelCopyTask`.

## Expected outcome

Cascade signal-only is fast (it's what's left after data movement is
removed). Phase 2 offset walk is one pass through the tree (no data
movement) — cheap. Phase 3 is fully parallel per leaf at TILE
granularity — close to memcpy bandwidth.

Target: nested-for_each scalar deterministic_aggregate at
**400–800 Melem/s**, matching the non-deterministic
`.aggregate(...)` floor at the same shape.

## Phasing

1. Add `subtree_leaf_count` to `DetAggregateView`. Wire its atomicAdd
   into the existing cascade (Phase 1).
2. Build `AggregateOffsetTask` that walks subtrees DFS to assign
   offsets + append to flat leaf array.
3. Build `AggregateParallelCopyTask` that iterates flat leaf array.
4. Switch root-cascade dispatch to spawn `AggregateOffsetTask`.
5. Run full perf suite. Verify nested benchmark hits target.
6. Delete dead tagged-pointer code from prior redesign.

## Risk areas

- **Branching recurse with variable subtask counts**: same two-pass
  works as long as `subtree_leaf_count` is summed correctly via
  atomicAdd through chain drain.
- **Empty subtrees**: zero-leaf paths still need to be detected
  during offset walk. `subtree_leaf_count == 0` slots are skipped.
- **Memory ordering**: Phase 2 reads `subtree_leaf_count` set by
  Phase 1's atomicAdd; pairing with `__threadfence()` after the add
  + the `executor->submit` queue handshake should give the right
  visibility (single-producer pattern from previous redesign).
