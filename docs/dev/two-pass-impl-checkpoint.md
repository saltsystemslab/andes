# Two-pass det_aggregate — implementation checkpoint

## Data structures

### Per-view (added to DetAggregateView<T>)

```cpp
uint32_t  depth;           ///< 0 for root, set at allocation as parent.depth + 1
uint64_t  base_offset;     ///< Phase-2 input: set by parent processing
void*     op_ctx;          ///< AggregateOpContext<E>* (type-erased)
```

### AggregateOpContext<E>

Allocated once per `deterministic_aggregate` flow, lifetime: root spawn → epilogue.
Pointer carried via every view's `op_ctx` (inherited from parent at allocation).

```cpp
template<typename E>
struct AggregateOpContext {
    static constexpr uint32_t MAX_DEPTH = 32;

    // Per-level view registry. level_views[d] is the array of all views
    // at depth d, populated as the cascade allocates them. Grows via
    // atomic-claim-slot in a chunked-array scheme.
    uint32_t  level_count[MAX_DEPTH];          // atomic
    DetAggregateView<LeafContrib<E>>** level_views[MAX_DEPTH];
    uint32_t  level_capacity[MAX_DEPTH];

    uint32_t  max_depth;                       // atomic max(depth) observed

    E*        out_buf;                         // allocated at epilogue dispatch
    uint64_t  total_leaves;                    // root.subtree_elem_count

    // Type-erased epilogue dispatch — set at root spawn.
    DeterministicAggregateMetadata<E>* meta;
    // Continuation plumbing: stored as void* + a function pointer that
    // knows how to instantiate the templated createNextTask call.
    void*     task_path_ptr;
    void*     executor;
    using EpilogueFn = void(*)(AggregateOpContext<E>*);
    EpilogueFn epilogue_fn;
};
```

### Phase 2 task — `AggregateMaterializeLevelTask`

Launched D times sequentially via `executor->defer`, one per cascade depth.

```cpp
template<typename E, ...>
struct AggregateMaterializeLevelTask : GpuTaskBase {
    AggregateOpContext<E>* ctx;
    uint32_t level;         // which depth this task handles
    uint32_t pending_blocks; // atomic; last block dispatches next level

    __device__ AggregateMaterializeLevelTask(ctx, level)
      : GpuTaskBase(n_threads_in_task = ctx->level_count[level],
                    block_size = TILE),
        ...
    { ... }

    __device__ bool run(...) {
        auto* view = ctx->level_views[level][logical_tid];

        // Cooperative load slot.count -> shared mem
        // Block-cooperative exclusive scan -> slot_offsets[K] in shared mem
        // For each slot (parallel across threads):
        //   compute slot_off = view->base_offset + slot_offsets[i]
        //   dispatch on tag:
        //     LEAF/INLINE: write out_buf[slot_off] = value
        //     VIEW: untag, set sub_view->base_offset = slot_off
        //     CHAIN: thread 0 walks chunks, sets each chunk-sub-view's
        //       base_offset (cumulative within slot_off..slot_off+count)

        __syncthreads();
        if (block_id == 0) {
            atomicSub(&pending_blocks, 1);
            // last block per level: defer next level OR epilogue
        }
    }
};
```

### Phase 3 epilogue — uses existing pattern

After last level finishes (level D-1):
- bulk_init result CV from `ctx->out_buf` of size `ctx->total_leaves`.
- Set `meta->vector = vec`.
- Free `ctx->out_buf`, `ctx->level_views[*]`, the views themselves, chain chunks/chains.
- Queue EXTRACT_AGGREGATE_RESULT continuation via `task_path_ptr->createNextTask<...>(...)`.

## Cascade changes

1. Each view allocate: set `depth = parent.depth + 1` (0 for root). Set `op_ctx` from parent (or allocate it for root). Register in `ctx->level_views[depth]` via atomic claim-slot.
2. Cascade-up: same as today (signal-only with tagged slot writes). The cascade still writes tagged-view / tagged-chain pointers into parent slots so Phase 2 knows where to descend.
3. `subtree_leaf_count` (= root `total_leaves`) is implicit in `slot.count` (already set today by cascade). No new field needed.
4. Chain drain: leave as-is for now (write tagged-chain into parent subtree slot). Phase 2's CHAIN handler walks chunks.

## Allocation ordering question

Each view is registered in `level_views[depth]` during cascade. To allocate
the storage for `level_views[depth]`, we need to know the capacity. Two
options:
- (a) Pre-allocate huge capacity per level (wasteful).
- (b) Grow via atomic CAS: each view that finds capacity exhausted
  allocates a doubled-size new array, CASes it in, and copies old
  pointers over. Standard concurrent-vector pattern.

Option (b) is what I'll implement. Initial capacity per level = 16. Grow
on demand.

## Phase 2 dispatch chain

Root cascade drainer:
1. Compute `total_leaves` from root view (sum of slot counts).
2. Allocate `ctx->out_buf` of size `total_leaves * sizeof(E)`.
3. Set `root.base_offset = 0`.
4. Allocate + submit `AggregateMaterializeLevelTask<level=0>`.

In `AggregateMaterializeLevelTask<level=L>`:
- Process all views at depth L.
- Last block: if L+1 ≤ ctx->max_depth, defer `AggregateMaterializeLevelTask<level=L+1>`. Otherwise defer epilogue.

## What stays vs goes

Stays:
- `LeafContrib<E>` slot type, tagged-pointer encoding (AGG_TAG_LEAF / VIEW / CHAIN / INLINE).
- Cascade structure (pending counters, parent_view / parent_chain / parent_slot).
- `AggregateSubtreeChain` + chunks (chain still used as spawn-time variable accumulator).

Goes:
- Old `agg_walk_view` / `agg_walk_chain` / `agg_walk_and_copy` (descent-per-finalize).
- `AggregateFinalizeTask` — replaced by level tasks.
- The single-thread per-root-subtree DFS walks.
