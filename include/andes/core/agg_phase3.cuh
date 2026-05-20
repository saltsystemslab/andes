/**
 * @file agg_phase3.cuh
 * @brief Phase 3 cascade data structures for `deterministic_aggregate`.
 *
 * Phase 3 = `deterministic_aggregate` with one of {nested for_each,
 * recurse, subflow, while_loop} between the outermost FOR_EACH and the
 * DETERMINISTIC_AGGREGATE op. The cascade produces a deterministic order
 * across a dynamic spawn tree.
 *
 * Phase 1 (stride-1 scalar) and Phase 2 (stride-1 vec) are handled by
 * `det_aggregate_view.cuh` + the inline finalize in task.cuh; this file
 * is independent of those paths.
 *
 * Design (clean room rewrite — replaces det_aggregate_view.cuh's cascade):
 *
 *   - `AggOp<E>` is the per-operation shared context, allocated once at
 *     root spawn, carried via every node's `op` pointer. Holds the
 *     per-depth node registry used by Phase 2's materialize-level
 *     dispatch.
 *
 *   - `AggNode<E>` is one cascade-tree node (replaces DetAggregateView's
 *     role). Each FOR_EACH-spawn or ctx.subtask sub-view-spawn allocates
 *     an AggNode plus a flexible array of AggSlot at the same allocation.
 *
 *   - `AggSlot<E>` is 16 bytes: `{count, tagged}`. Low 2 bits of
 *     `tagged` encode kind (LEAF, CHILD, CHAIN, INLINE).
 *
 *   - `AggChain<E>` is a linked list of AggChunk for collecting variable-
 *     count ctx.subtask spawns. Drains into a single AggNode subtree slot
 *     at the body's level (tagged CHAIN).
 *
 * Phase 1 (cascade) is signal-only: leaves write slots, atomicSub
 * pending, propagate up via tagged CHILD writes into parent slots. No
 * data copying.
 *
 * Phase 2 is per-level dispatch of `AggMaterializeLevelTask`, which
 * cooperatively scans each node's slots, writes leaf data + INLINE
 * values directly to out_buf at known offsets, and propagates
 * base_offset to child nodes.
 *
 * Phase 3 is the epilogue: bulk_init the result CV from out_buf and
 * queue the continuation.
 */

#ifndef ANDES_AGG_PHASE3_CUH
#define ANDES_AGG_PHASE3_CUH

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cstdint>
#include <type_traits>

namespace andes {

// Forward declarations.
template<typename E> struct AggOp;
template<typename E> struct AggNode;
template<typename E> struct AggChain;
template<typename E> struct AggChunk;

// Slot kinds (low 2 bits of `tagged` field).
inline constexpr uint64_t AGG_KIND_MASK   = 0x3ull;
inline constexpr uint64_t AGG_KIND_LEAF   = 0x0ull;
inline constexpr uint64_t AGG_KIND_CHILD  = 0x1ull;
inline constexpr uint64_t AGG_KIND_CHAIN  = 0x2ull;
inline constexpr uint64_t AGG_KIND_INLINE = 0x3ull;

// `agg_inline_fits<E>` is also declared in det_aggregate_view.cuh (which
// task.cuh still includes for Phase 1/2). Since both headers share the
// same definition, we don't redeclare here.

/// 16-byte slot. Per-leaf data lives in `tagged` (tagged pointer or
/// inline value); `count` carries element count for that slot's subtree.
template<typename E>
struct AggSlot {
    uint64_t count;     ///< 0 = empty; else element count at this slot
    uint64_t tagged;    ///< (ptr or value) | kind
};

/// Per-cascade-level tree node. Replaces DetAggregateView for Phase 3.
/// `slots[fanout]` follows in the same allocation.
template<typename E>
struct AggNode {
    AggOp<E>*    op;             ///< shared op context
    AggNode<E>*  parent;          ///< nullptr at root
    AggSlot<E>*  parent_slot;     ///< this node's slot in parent (or chain chunk slot)
    uint32_t*    parent_pending;  ///< atomicSub on cascade-up
    AggChain<E>* parent_chain;    ///< set if cascade goes through a chain

    uint32_t depth;              ///< 0 for root, parent.depth + 1 otherwise
    uint32_t fanout;             ///< == slot count
    uint32_t pending;            ///< atomic, drains to 0 when all slots settled
    uint32_t _pad;               ///< align next 8-byte field
    uint64_t total_elements;     ///< subtree total; set when cascade fires here
    uint64_t base_offset;        ///< Phase 2 input: parent.base_offset +
                                  ///<   prefix-sum of earlier siblings.
    // [fanout AggSlot<E>] follows.

    __device__ AggSlot<E>* slots() {
        return reinterpret_cast<AggSlot<E>*>(
            reinterpret_cast<char*>(this) + sizeof(AggNode<E>));
    }
};

/// Chunked storage for ctx.subtask spawns. Each body's chain holds the
/// variable number of sub-task sub-trees. Drained into a single CHAIN
/// slot in the body's parent node at body cascade time.
template<typename E>
struct AggChunk {
    static constexpr uint32_t CAPACITY = 8u;
    AggSlot<E> slots[CAPACITY];
    AggChunk<E>* next;
};

template<typename E>
struct AggChain {
    AggNode<E>*    parent_node;    ///< body's node (the chain lands here)
    uint32_t       parent_slot_idx; ///< body_slot+1 — subtree slot in parent_node
    uint32_t       count;           ///< total ctx.subtask calls
    uint32_t       pending;         ///< 1 (body release) + count − settled
    uint32_t       _pad;
    uint64_t       total_elements;  ///< sum of chunk slot counts (set at drain)
    AggChunk<E>*   head;
    AggChunk<E>*   tail;
};

/// Chunked-list segment for the per-depth node registry. Each segment
/// holds CAPACITY pointers; on overflow a new segment is atomically
/// chained on via CAS. Concurrent writers never need to migrate data, so
/// the registry has no read/write races during growth.
template<typename E>
struct AggLevelChunk {
    static constexpr uint32_t CAPACITY = 1024u;
    AggNode<E>* nodes[CAPACITY];
    AggLevelChunk<E>* next;
};

/// Per-operation shared context. Lifetime: root AggNode allocation →
/// AggEpilogueTask.
template<typename E>
struct AggOp {
    static constexpr uint32_t MAX_DEPTH = 32u;

    // Per-depth node registry implemented as a chunked linked list. Each
    // AggNode is registered at allocation via atomic claim-slot. The
    // head segment is lazily allocated on first registration at that
    // depth, then chained on overflow (also under atomic guard).
    uint32_t             node_count[MAX_DEPTH];   ///< atomic; total registered at depth
    AggLevelChunk<E>*    chunk_head[MAX_DEPTH];   ///< first segment (nullptr until needed)
    uint32_t             chunk_extend_lock[MAX_DEPTH];

    uint32_t     max_depth;
    uint32_t     _pad;

    // Output buffer (allocated at Phase 2 dispatch) and total element
    // count (= root.total_elements after cascade).
    E*           out_buf;
    uint64_t     total_elements;

    // For the epilogue's continuation creation.
    void*        meta;        ///< type-erased DeterministicAggregateMetadata<E>*
};

// ── Slot tagging helpers ─────────────────────────────────────────────────

template<typename E>
__device__ inline uint64_t agg_slot_kind(const AggSlot<E>& s) {
    return s.tagged & AGG_KIND_MASK;
}

template<typename E>
__device__ inline void* agg_slot_untagged_ptr(const AggSlot<E>& s) {
    return reinterpret_cast<void*>(s.tagged & ~AGG_KIND_MASK);
}

template<typename E>
__device__ inline uint64_t agg_pack_child(AggNode<E>* node) {
    return reinterpret_cast<uint64_t>(node) | AGG_KIND_CHILD;
}

template<typename E>
__device__ inline uint64_t agg_pack_chain(AggChain<E>* chain) {
    return reinterpret_cast<uint64_t>(chain) | AGG_KIND_CHAIN;
}

template<typename E>
__device__ inline uint64_t agg_pack_leaf(E* buf) {
    return reinterpret_cast<uint64_t>(buf) | AGG_KIND_LEAF;
}

/// Pack a value < 4 bytes into the upper 62 bits of `tagged`. The
/// (uint64_t) return type distinguishes this from the older homonym in
/// det_aggregate_view.cuh which returns E*.
template<typename E>
__device__ inline uint64_t agg_pack_inline_p3(E value) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &value, sizeof(E));
    return (static_cast<uint64_t>(bits) << 2) | AGG_KIND_INLINE;
}

/// Inverse of agg_pack_inline_p3.
template<typename E>
__device__ inline E agg_unpack_inline_p3(uint64_t tagged) {
    uint32_t bits = static_cast<uint32_t>(tagged >> 2);
    E value;
    __builtin_memcpy(&value, &bits, sizeof(E));
    return value;
}

// ── Allocation + registration ────────────────────────────────────────────

/// Allocate a fresh AggNode with `fanout` slots. Slots are zero-initialised
/// (count=0, tagged=0 → empty). Returns nullptr on alloc failure.
template<typename E>
__device__ inline AggNode<E>* agg_node_alloc(
    AggOp<E>*    op,
    AggNode<E>*  parent,
    AggSlot<E>*  parent_slot,
    uint32_t*    parent_pending,
    AggChain<E>* parent_chain,
    uint32_t     fanout,
    uint32_t     depth)
{
    const uint64_t bytes = sizeof(AggNode<E>) + static_cast<uint64_t>(fanout) * sizeof(AggSlot<E>);
    void* mem = andes::global_malloc(bytes);
    if (mem == nullptr) return nullptr;
    auto* node = static_cast<AggNode<E>*>(mem);
    node->op             = op;
    node->parent         = parent;
    node->parent_slot    = parent_slot;
    node->parent_pending = parent_pending;
    node->parent_chain   = parent_chain;
    node->depth          = depth;
    node->fanout         = fanout;
    node->pending        = fanout;       // drains to 0 when every slot settled
    node->_pad           = 0u;
    node->total_elements = 0;
    node->base_offset    = 0;
    // Zero slots so kind==0 (LEAF), count==0 (empty) by default.
    char* raw = reinterpret_cast<char*>(node) + sizeof(AggNode<E>);
    const uint64_t slot_bytes = static_cast<uint64_t>(fanout) * sizeof(AggSlot<E>);
    for (uint64_t i = 0; i < slot_bytes; ++i) raw[i] = 0;
    return node;
}

/// Allocate + zero-initialise a fresh chunk for the level registry.
template<typename E>
__device__ inline AggLevelChunk<E>* agg_level_chunk_alloc_fresh() {
    void* mem = andes::global_malloc(sizeof(AggLevelChunk<E>));
    andes_assert(mem != nullptr, "agg_level_chunk_alloc_fresh: alloc failed\n");
    auto* chunk = static_cast<AggLevelChunk<E>*>(mem);
    for (uint32_t k = 0; k < AggLevelChunk<E>::CAPACITY; ++k) chunk->nodes[k] = nullptr;
    chunk->next = nullptr;
    __threadfence();   // publish nodes[]/next inits before this ptr becomes visible
    return chunk;
}

/// Atomic load of a chunk pointer with acquire semantics. The matching
/// release is the __threadfence() in agg_level_chunk_alloc_fresh().
template<typename E>
__device__ inline AggLevelChunk<E>* agg_atomic_load_chunk_ptr(AggLevelChunk<E>** addr) {
    unsigned long long v = atomicAdd(reinterpret_cast<unsigned long long*>(addr), 0ULL);
    return reinterpret_cast<AggLevelChunk<E>*>(v);
}

/// Atomic CAS publish of a chunk pointer (0 → candidate). Returns the
/// observed prior value: 0 means we won, non-zero means someone else
/// published first (caller should free `candidate` and use the returned).
template<typename E>
__device__ inline AggLevelChunk<E>* agg_atomic_cas_chunk_ptr(
    AggLevelChunk<E>** addr, AggLevelChunk<E>* candidate)
{
    unsigned long long got = atomicCAS(
        reinterpret_cast<unsigned long long*>(addr),
        0ULL,
        reinterpret_cast<unsigned long long>(candidate));
    return reinterpret_cast<AggLevelChunk<E>*>(got);
}

/// Walk the chunked registry to find the segment containing slot `idx`.
/// Lazily extends the list as needed using speculative-allocate + CAS-publish
/// so concurrent writers never race on data migration.
template<typename E>
__device__ inline AggLevelChunk<E>* agg_level_chunk_for_idx(
    AggOp<E>* op, uint32_t depth, uint32_t idx)
{
    // Get-or-allocate the head chunk via CAS.
    AggLevelChunk<E>* head = agg_atomic_load_chunk_ptr<E>(&op->chunk_head[depth]);
    if (head == nullptr) {
        AggLevelChunk<E>* candidate = agg_level_chunk_alloc_fresh<E>();
        AggLevelChunk<E>* prev = agg_atomic_cas_chunk_ptr<E>(&op->chunk_head[depth], candidate);
        if (prev == nullptr) {
            head = candidate;
        } else {
            andes::global_free(candidate);
            head = prev;
        }
    }

    const uint32_t chunk_idx = idx / AggLevelChunk<E>::CAPACITY;
    AggLevelChunk<E>* cur = head;
    for (uint32_t c = 0; c < chunk_idx; ++c) {
        AggLevelChunk<E>* next = agg_atomic_load_chunk_ptr<E>(&cur->next);
        if (next == nullptr) {
            AggLevelChunk<E>* candidate = agg_level_chunk_alloc_fresh<E>();
            AggLevelChunk<E>* prev = agg_atomic_cas_chunk_ptr<E>(&cur->next, candidate);
            if (prev == nullptr) {
                next = candidate;
            } else {
                andes::global_free(candidate);
                next = prev;
            }
        }
        cur = next;
    }
    return cur;
}

/// Register a node in op->chunk_head[depth]. Chunked-list registry —
/// concurrent writers never race on data migration (only on chunk
/// extension, which is mutex-locked).
template<typename E>
__device__ inline void agg_node_register(AggOp<E>* op, AggNode<E>* node) {
    if (op == nullptr) return;
    const uint32_t depth = node->depth;
    if (depth >= AggOp<E>::MAX_DEPTH) return;
    atomicMax(&op->max_depth, depth);

    const uint32_t idx = atomicAdd(&op->node_count[depth], 1u);
    AggLevelChunk<E>* chunk = agg_level_chunk_for_idx<E>(op, depth, idx);
    const uint32_t in_chunk = idx % AggLevelChunk<E>::CAPACITY;
    chunk->nodes[in_chunk] = node;
    __threadfence();
}

/// Look up the i-th registered node at `depth`. O(i / CAPACITY) walk.
template<typename E>
__device__ inline AggNode<E>* agg_node_at(AggOp<E>* op, uint32_t depth, uint32_t i) {
    AggLevelChunk<E>* cur = op->chunk_head[depth];
    uint32_t chunk_idx = i / AggLevelChunk<E>::CAPACITY;
    uint32_t in_chunk  = i % AggLevelChunk<E>::CAPACITY;
    for (uint32_t c = 0; c < chunk_idx; ++c) {
        if (cur == nullptr) return nullptr;
        cur = cur->next;
    }
    return cur == nullptr ? nullptr : cur->nodes[in_chunk];
}

/// Initialise a freshly-allocated AggOp.
template<typename E>
__device__ inline void agg_op_init(AggOp<E>* op, void* meta) {
    for (uint32_t d = 0; d < AggOp<E>::MAX_DEPTH; ++d) {
        op->node_count       [d] = 0u;
        op->chunk_head       [d] = nullptr;
        op->chunk_extend_lock[d] = 0u;
    }
    op->max_depth      = 0u;
    op->_pad           = 0u;
    op->out_buf        = nullptr;
    op->total_elements = 0;
    op->meta           = meta;
}

/// Reserve the next slot in `chain` for an upcoming ctx.subtask sub-AggNode
/// cascade. Returns a pointer to the slot the sub-node will write into.
template<typename E>
__device__ inline AggSlot<E>* agg_chain_reserve_slot(AggChain<E>* chain) {
    const uint32_t n = chain->count++;
    const uint32_t in_chunk = n % AggChunk<E>::CAPACITY;
    AggChunk<E>* chunk = chain->tail;
    if (in_chunk == 0u) {
        void* cmem = andes::global_malloc(sizeof(AggChunk<E>));
        if (cmem == nullptr) return nullptr;
        auto* fresh = static_cast<AggChunk<E>*>(cmem);
        for (uint32_t k = 0; k < AggChunk<E>::CAPACITY; ++k) {
            fresh->slots[k] = AggSlot<E>{0, 0};
        }
        fresh->next = nullptr;
        if (chain->head == nullptr) chain->head = fresh;
        else                         chain->tail->next = fresh;
        chain->tail = fresh;
        chunk = fresh;
    }
    return &chunk->slots[in_chunk];
}

/// Sum chunk slot counts to compute the chain's total element count.
template<typename E>
__device__ inline uint64_t agg_chain_total(AggChain<E>* chain) {
    uint64_t total = 0;
    AggChunk<E>* cur = chain->head;
    uint32_t i = 0;
    const uint32_t n = chain->count;
    while (cur != nullptr && i < n) {
        uint32_t in_chunk = n - i;
        if (in_chunk > AggChunk<E>::CAPACITY) in_chunk = AggChunk<E>::CAPACITY;
        for (uint32_t k = 0; k < in_chunk; ++k) total += cur->slots[k].count;
        i += in_chunk;
        cur = cur->next;
    }
    return total;
}

}  // namespace andes

#endif  // ANDES_AGG_PHASE3_CUH
