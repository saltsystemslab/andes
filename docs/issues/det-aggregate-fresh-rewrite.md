# det_aggregate Phase 3 — fresh rewrite

After multiple iterations on the cascade design, the existing structures
have accumulated complexity that's hard to extend without subtle bugs.
This is a clean-room rewrite of just the Phase 3 path
(`deterministic_aggregate` with nested for_each / recurse / subflow /
while_loop in the prefix).

Phase 1 (stride-1 scalar) and Phase 2 (stride-1 vec) keep their existing
implementations — they don't go through a cascade and aren't affected.

## Goal

Match non-deterministic `.aggregate(...)` performance at nested-for_each
shape (~800 Melem/s on 1024×1024×24) by:
1. Two-pass execution (cascade tree-build → parallel materialize).
2. Parallel writes — one thread per leaf, all writing concurrently to a
   single output buffer at known offsets.

## Data structures (separate from det_reduce / old det_aggregate)

### `AggSlot<E>` — per-slot entry (16 bytes)

```cpp
template<typename E>
struct AggSlot {
    uint64_t count;     // 0 = empty
    uint64_t tagged;    // low 2 bits = kind, rest = pointer or inline value
};
```

Kinds (low 2 bits of `tagged`):
- `0` LEAF: `tagged & ~3` is a raw `E*` buffer of `count` elements.
- `1` CHILD: `tagged & ~3` is a `AggNode<E>*` whose subtree contributes
  `count` elements.
- `2` CHAIN: `tagged & ~3` is a `AggChain<E>*` from recurse ctx.subtask.
- `3` INLINE: the value itself (sizeof ≤ 6 bytes after the 2-bit tag) is
  encoded in the upper bits of `tagged`. `count` is 1.

### `AggNode<E>` — cascade tree node (replaces DetAggregateView)

```cpp
template<typename E>
struct AggNode {
    AggOp<E>*    op;             // shared op context
    AggNode<E>*  parent;          // nullptr at root
    AggSlot<E>*  parent_slot;     // pointer to this node's slot in parent
                                  //   OR pointer to chain chunk slot
    uint32_t*    parent_pending;  // atomicSub on cascade-up
    AggChain<E>* parent_chain;    // set if cascade goes into a chain
    
    uint32_t depth;
    uint32_t fanout;              // == slot count
    uint32_t pending;             // atomic, drains to 0
    uint64_t total_elements;      // subtree total (set when cascade fires)
    uint64_t base_offset;         // Phase 2 input: set by parent's processing
    
    // [fanout AggSlot<E>] follows in the same allocation.
};
```

### `AggChain<E>` — recurse subtask collector

```cpp
template<typename E>
struct AggChunk {
    static constexpr uint32_t CAPACITY = 8;
    AggSlot<E> slots[CAPACITY];
    AggChunk<E>* next;
};

template<typename E>
struct AggChain {
    AggNode<E>* parent_node;          // body's node
    uint32_t    parent_slot_idx;       // body_slot+1 in parent_node
    uint32_t    count;                  // # subtask calls
    uint32_t    pending;                // atomic; drains when all subtasks land + body releases
    uint64_t    total_elements;         // chain's element total (set at drain)
    AggChunk<E>* head;
    AggChunk<E>* tail;
};
```

### `AggOp<E>` — per-operation shared context

```cpp
template<typename E>
struct AggOp {
    static constexpr uint32_t MAX_DEPTH = 32;
    
    DeterministicAggregateMetadata<E>* meta;
    
    // Per-depth registry of nodes. Growable.
    uint32_t   node_count   [MAX_DEPTH];   // atomic
    uint32_t   node_capacity[MAX_DEPTH];
    AggNode<E>** nodes      [MAX_DEPTH];
    uint32_t   grow_lock    [MAX_DEPTH];
    
    uint32_t   max_depth;                  // atomic max
    
    // Phase 2/3 outputs.
    E*         out_buf;                    // allocated by root drainer
    uint64_t   total_elements;             // = root->total_elements
};
```

## Cascade (Phase 1) — signal-only with registration

When a leaf writes its slot:
- Set `slot.count = 1` (for scalar) or `slot.count = N` (for vec).
- Set `slot.tagged = INLINE_packed(value)` or `LEAF | (ptr << 2)`.
- `__threadfence()`.
- atomicSub on `node->pending`.

When a cascade level fires (last writer atomically drains pending to 0):
- Sum child slot counts → `node->total_elements`.
- Write tagged `CHILD` slot into parent_slot (or parent chain chunk slot).
- atomicSub parent_pending.
- If parent done, recurse up.

At root (parent==nullptr):
- Set `op->total_elements = total`.
- Allocate `op->out_buf[total]`.
- Set `root->base_offset = 0`.
- Submit `AggMaterializeLevelTask<level=0>`.

Each node ALSO registers in `op->nodes[depth]` at allocation time (atomic
claim slot, with CAS-based lazy capacity growth).

## Materialize (Phase 2) — log-parallel offset assign + write

`AggMaterializeLevelTask<level=L>`:
- `n_threads_in_task = op->node_count[L]`, `block_size = TILE = 256`.
- Each block handles one node at depth L. TILE threads cooperate.
- Each block:
  1. Cooperative prefix-sum over slot counts → in-shared-memory `offsets[K]`.
  2. Parallel per-slot dispatch (each thread takes one slot stride-TILE):
     - LEAF/INLINE: write `out_buf[base + offsets[i]]` = value.
     - CHILD: set `child_node->base_offset = base + offsets[i]`.
     - CHAIN: walk chunks, set each chunk's CHILD entry's
       `base_offset = base + slot_off + cumulative_count_in_chain`.
  3. Free this node after consuming.
- Block-0-per-task does the pending_blocks atomicSub. Last block defers
  the next level task (or the epilogue if at max_depth).

D sequential task launches via `executor->defer`. Each level is parallel
across all nodes at that depth.

## Epilogue (Phase 3) — bulk_init + continuation

`AggEpilogueTask`:
- Allocate result `ConcurrentVector<E>`.
- `vec->bulk_init(op->out_buf, op->total_elements)`.
- Set `op->meta->vector = vec`.
- Free `op->out_buf`, per-depth node arrays, `op` itself.
- Queue `EXTRACT_AGGREGATE_RESULT` via `task_path_ptr->createNextTask<...>`.

## Slot tagging helpers — unchanged conceptually

```cpp
inline constexpr uintptr_t AGG_KIND_LEAF   = 0;
inline constexpr uintptr_t AGG_KIND_CHILD  = 1;
inline constexpr uintptr_t AGG_KIND_CHAIN  = 2;
inline constexpr uintptr_t AGG_KIND_INLINE = 3;

// pack value into tagged field, unpack on read.
template<typename E> __device__ uint64_t agg_pack_inline(E v);
template<typename E> __device__ E         agg_unpack_inline(uint64_t tagged);
template<typename E> __device__ uintptr_t agg_kind(AggSlot<E> s);
```

## File layout

- `include/andes/core/agg_phase3.cuh` — `AggOp`, `AggNode`, `AggChain`,
  `AggSlot`, tagging helpers, node allocation + registration.
- `include/andes/core/agg_phase3_join.cuh` — cascade signal-up, level
  tasks, epilogue.
- `include/andes/core/task.cuh` — DET_AGGREGATE handler dispatches to
  new path for stride-2 (Phase 3); stride-1 unchanged.
- `include/andes/core/task_path.cuh` — ctx.subtask spawns AggChain +
  AggNode for stride-2; stride-1 unchanged.
- `include/andes/core/det_aggregate_view.cuh` — kept for Phase 1/2 only.
- `include/andes/core/det_aggregate_join.cuh` — deleted (old cascade).

## What this does not yet handle

- The "chain elision when only one ctx.subtask" optimisation. Defer.
- Truly logarithmic intra-level scan via Blelloch parallel prefix.
  Initial impl uses single-thread scan per node (K bounded by 2*fanout,
  typically ≤ 2048; one thread doing 2048 ops is microseconds). Can
  upgrade later.
- Per-leaf storage management — buffer ownership stays with the slot
  pointer; freed by materialize when the slot is consumed.
