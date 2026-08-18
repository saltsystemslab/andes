# det_aggregate redesign: deferred-flatten finalize (mirror det_reduce)

**Status:** Proposed. Replaces Perf-2 (#41), Perf-3 (#42), and
Phase-3e race investigation. Baseline is the inline-only commit on
`deterministic-aggregate` (AGG_INLINE_CONCAT_THRESHOLD = UINT64_MAX),
which closes the race but is ~140× slower than det_reduce.

---

## Premise

det_reduce already has the structural pieces we need: stride-2 slot
layout, per-body chain merge for `ctx.subtask` cascades, atomicSub
pending counters, and a tile-parallel terminal `JoinTask`. The only
piece we got wrong in det_aggregate was the **finalize** — we
concatenated at every cascade level, paying O(D × elements) memory
traffic and reintroducing the parallel-spawn race we couldn't close.

The redesign keeps the cascade structure verbatim and replaces only
the concat steps.

---

## What stays

- `DetAggregateView<LeafContrib<E>>` slot layout (stride-1 and stride-2).
- `AggregateSubtreeChain<E>` / `AggregateSubtreeChunk<E>` for ctx.subtask cascades.
- `view->pending`, `chain->pending`, `has_subtree` synchronisation paths.
- `det_view_slot_idx + tid * spc` deterministic slot assignment.
- `DET_AGGREGATE` handler's leaf write into `body_slot`.
- All Phase 3a–3d operator coverage (recurse, nested for_each, subflow, while_loop).

## What changes — the finalize

**Today (per-level concat — racy and 140× slow):**
```
cascade_finalize(view):
    total = sum(slots[i].count for i in view.slots)
    buf = malloc(total)
    for slot in view.slots:
        memcpy(buf + off, slot.data, slot.count)
        free(slot.data)
        off += slot.count
    write LeafContrib{buf, total} into parent slot
    atomicSub(parent->pending)
    if last: cascade_finalize(parent)  // does the same again
```

Every cascade level reallocates the entire buffer and re-copies all of
its leaves' data. For depth D the same element gets copied D times.

**Proposed (deferred-flatten — single bulk copy at terminal):**
```
cascade_finalize(view):
    atomicSub(parent->pending)
    if last_at_parent: cascade_finalize(parent)  // no copy
    if at_root:
        total_count = walk_tree_summing_counts(root_view)
        result_buf = malloc(total_count)
        bulk_copy_in_traversal_order(root_view, result_buf)
        result_cv->bulk_init(result_buf, total_count)
        free per-leaf buffers
```

Intermediate cascade levels just **propagate the synchronisation
signal** (atomicSub on pending). No allocation, no copy. The root walks
the tree exactly once and copies each leaf's data into its
deterministic offset.

## Det_reduce mapping

| det_reduce | det_aggregate (new) |
|------------|---------------------|
| slot = T (scalar value) | slot = LeafContrib<E>{data, count} |
| cascade combines partials via `reducer::combine` | cascade does nothing (signal only) |
| terminal JoinTask: tile-parallel fold across slots | terminal walk: prefix-sum counts → bulk_copy_in_traversal_order |
| writes to `meta->reducer.accumulator` | writes to `meta->vector` via bulk_init |
| chain merge: sequential fold of chunk slots | chain merge: still walk chunks, but don't materialise — just record their (data,count) into the parent's subtree slot |

## Terminal walk details

The terminal walk is a depth-first traversal of the cascade tree
rooted at the root DetAggregateView. Slot order at each level is the
deterministic spawn order (body slots first by `body_slot`, then
subtree slots if `has_subtree==1`).

**Pass 1 (count):**
```
__device__ uint64_t walk_count(DetAggregateView<LeafContrib<E>>* v) {
    uint64_t total = 0;
    for slot s in v->slots():
        if s.is_subtree_slot && s.data points-to-child-view:
            total += walk_count(child_view);
        else:
            total += s.count;
    return total;
}
```

**Pass 2 (copy):**
```
__device__ void walk_copy(DetAggregateView<LeafContrib<E>>* v,
                          E* out, uint64_t& off) {
    for slot s in v->slots():
        if s.is_subtree_slot && s.data points-to-child-view:
            walk_copy(child_view, out, off);
        else:
            memcpy(out + off, s.data, s.count * sizeof(E));
            free(s.data);
            off += s.count;
}
```

**Two-pass vs single-pass tradeoff:** the explore notes det_reduce's
JoinTask is tile-parallel. For aggregate we have a simpler structure
because each slot is independent (no associative combine needed). We
can run the two passes single-threaded on the root finalize thread,
or parallelise pass 2 across a single block using cooperative groups
(like the original AggregateConcatTask intended, but contained within
a single kernel — no CDP spawn, no cross-kernel hazard).

Start single-threaded for correctness baseline; add cooperative-block
parallelism once correct.

## Chain-slot representation change

Today, when a ctx.subtask chain drains, it eagerly concatenates the
chunk slots into a single LeafContrib and writes that into the parent
view's subtree slot. The concat call (`aggregate_chain_concat`) is one
of the per-level concat sites we're trying to eliminate.

**New representation:** the parent view's subtree slot points to the
**chain head**, not a materialised buffer. The terminal walk traverses
the chain at terminal time.

```cpp
struct AggregateChainHead {
    AggregateSubtreeChunk<E>* first_chunk;
    uint64_t                  total_count;  // sum of chunk slots' counts
};
```

Drain step writes `{first_chunk, total_count}` into the parent's
subtree slot. Walk traverses chunks at finalize. Chunks and per-chunk
buffers are freed by the walker (same lifetime as today, just
deferred).

## Allocation pressure improvement

Today: O(D × total_elements) bytes through Gallatin (each level
reallocates the same data).

New: O(total_elements) bytes — one allocation at the root for the
final buffer, plus the per-leaf buffers which already exist.

This is the dominant cause of the cross-process flakiness (LargeRoot
segfaulting on subsequent process invocations from fragmentation).

## Performance projection

det_reduce hits ~121 Melem/s on the same Andes infrastructure.
det_aggregate currently hits ~0.85 Melem/s. The dominant costs are
(1) D× redundant copies, (2) per-level allocator pressure. Removing
both should land aggregate within a small factor of reduce — call it
50–100 Melem/s as a target. The remaining gap is the per-leaf
malloc/free in the cascade chains.

## Implementation phases

1. **Refactor cascade to signal-only.** Strip
   `aggregate_view_concat` and `aggregate_chain_concat` calls from
   `aggregate_cascade_finalize` and `AggregateConcatTask` (the latter
   stays disabled). Cascade just decrements pendings and walks parent
   pointers.

2. **Chain head representation.** Convert chain drain to write
   `{first_chunk, total_count}` not a concat buffer.

3. **Terminal walk.** Implement `walk_count` and `walk_copy` for the
   root view. Allocate output buffer once, bulk_init into result CV.

4. **Run full suite.** Both correctness tests AND perf tests, plus the
   5-invocation BisectRepeat / LargeRoot loop that exposed the race.

5. **Parallelise terminal pass 2** (single block, cooperative).
   Optional — start single-threaded.

6. **Delete dead code.** Remove `AggregateConcatTask`,
   `AGG_INLINE_CONCAT_THRESHOLD`, sentinel-init + spin logic, the
   chain concat function. All of it is replaced by the terminal walk.

## What this does NOT fix

- The `NestedForEach` regression observed in inline-only runs is
  separate (a memory-access bug independent of the spawn race). It
  needs its own investigation, on the current code, before the
  redesign lands — otherwise we'll inherit it and not know.

- Variable-count Phase 2 (`F → LocalVector<T>*`) and Phase 3 mixed
  (recurse + ctx.subtask) need to be re-verified end-to-end. The
  bulk_init at the root has been flaky for variable-count layouts
  before (see Phase 2 bulk_init regression notes).

## Risks

- The "chain head" representation extends LeafContrib slot semantics
  with a "this is a chain, not a buffer" flag. Either reuse `data`
  with a sentinel high bit, or grow the slot to carry a tag.
  Probably worth a new struct `AggregateSlot` to make the variants
  explicit instead of overloading `LeafContrib`.

- Per-leaf buffers persist longer (until terminal walk vs released at
  next level). Peak live allocation rises slightly — but total
  allocation falls by O(D), so net pressure drops.

- Determinism is preserved because the traversal order is the
  deterministic spawn order — same as today's per-level concat
  order. No new ordering surface.
