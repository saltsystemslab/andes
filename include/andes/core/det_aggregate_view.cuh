/**
 * @file det_aggregate_view.cuh
 * @brief Per-spawn-site view array for `deterministic_aggregate`.
 *
 * Layout mirrors DetView (det_reduce_view.cuh): a header followed by a
 * `fanout * slots_per_child` slot array, with optional back-pointers
 * (parent, parent_slot, parent_pending) for the upward cascade when this
 * view is nested under a recurse / nested-for-each / subflow / while_loop
 * spawn site. Simple-segment chains (only TRANSFORM/FILTER/CARRY/READD
 * between FOR_EACH and DETERMINISTIC_AGGREGATE) allocate with
 * `slots_per_child=1` and `parent==nullptr` — those are the Phase 1 / Phase 2
 * paths and the cascade fields go unused.
 *
 * Per-leaf shapes:
 *   Phase 1: lambda returns T — slot stores T directly. `DetAggregateView<T>`.
 *   Phase 2: lambda returns LocalVector<T>* — leaf copies its contributions
 *            into a per-leaf global buffer and stores (data, count) in its
 *            slot. `DetAggregateView<LeafContrib<T>>`.
 *   Phase 3: stride-2 layout with `DetAggregateView<LeafContrib<T>>`. Slots
 *            hold tagged pointers (see "Slot tagging" below) so the cascade
 *            can stay signal-only and the terminal finalize task does all
 *            data movement in parallel.
 *
 * Slot tagging (Phase 2 / Phase 3 — slot type is LeafContrib<E>):
 *   `LeafContrib<E>::data` is a pointer; the low 2 bits encode the slot
 *   kind. All allocations come from gallatin which returns 16-byte aligned
 *   buffers, so the low 4 bits of any pointer are guaranteed zero.
 *
 *     AGG_TAG_LEAF  (0) — `data` is a raw E* buffer of `count` elements.
 *                         Final data; walker memcpys it and frees it.
 *     AGG_TAG_VIEW  (1) — `data` is a DetAggregateView<LeafContrib<E>>*
 *                         whose cascade has finalised. `count` is the
 *                         total element count across that subtree. The
 *                         walker recurses into the sub-view.
 *     AGG_TAG_CHAIN (2) — `data` is an AggregateSubtreeChain<E>* whose
 *                         drain has finalised. `count` is the total
 *                         across the chain's chunks. The walker iterates
 *                         the chain's chunk slots (each tagged again).
 *
 * Determinism contract: the output vector is the in-order concatenation of
 * slot contributions, walking the spawn tree in slot-index order. Across
 * runs it is bitwise identical.
 *
 * The cascade fields (parent, parent_slot, parent_pending, has_subtree,
 * slots_per_child) are populated by Phase 3 spawn sites that allocate
 * nested DetAggregateViews. Phase 1/2 sites leave them at their defaults
 * (nullptr / 0 / 1) and the last-writer finalisation runs unchanged.
 */

#ifndef ANDES_DET_AGGREGATE_VIEW_CUH
#define ANDES_DET_AGGREGATE_VIEW_CUH

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/local_vector.cuh>
#include <cstdint>
#include <type_traits>

namespace andes {

/// Map a `deterministic_aggregate` lambda's raw return type to the output
/// vector's element type. For Phase 1 (`R = T`), element is `R`. For Phase 2
/// (`R = LocalVector<T>*`), element is `T`. Implemented as a partial
/// specialisation so we don't try to access `::type` on the incomplete
/// `local_vector_ptr_element_type` primary template when R isn't a LV ptr.
template<typename R, bool IsVec = is_local_vector_ptr<R>::value>
struct det_agg_element_of {
    using type = R;
};
template<typename R>
struct det_agg_element_of<R, true> {
    using type = typename local_vector_ptr_element_type<R>::type;
};

/// Per-leaf / per-subtree contribution descriptor for Phase 2 / Phase 3.
///
/// In Phase 1 (stride-1 simple segment, scalar lambda return) slots store
/// the scalar T directly — `LeafContrib` isn't used.
///
/// In Phase 2 (stride-1, variable-count lambda return) every slot stores a
/// LeafContrib<T> with `data` pointing at the per-leaf buffer and the low
/// bits of `data` always zero (untagged — Phase 2 has no sub-views).
///
/// In Phase 3 (stride-2 with recurse / nested for_each / subflow / while_loop)
/// every slot stores a LeafContrib<T> whose `data` field is a TAGGED pointer
/// (see "Slot tagging" in the file header). The cascade writes tagged slots
/// signal-only; no data concatenation happens until the terminal finalize
/// task walks the tree.
template<typename T>
struct LeafContrib {
    T*       data;   ///< tagged pointer (Phase 3) or raw buffer (Phase 1/2)
    uint64_t count;  ///< element count in this slot's subtree
};

template<typename T>
struct DetAggregateView;

// ── Two-pass operation context ───────────────────────────────────────────
//
// One AggregateOpContext<E> is allocated per deterministic_aggregate flow
// at the root view's spawn site, and a pointer to it is propagated through
// every sub-view's `op_ctx` field as the cascade allocates them. Lifetime:
// root allocation → epilogue task. Holds the per-level view registry that
// Phase 2 (materialize) uses for dispatch.
//
// Type-erased plumbing for the epilogue (continuation task creation) is
// stored as void* + a function pointer so the context isn't templated on
// every cascade param.

template<typename E>
struct AggregateOpContext {
    static constexpr uint32_t MAX_DEPTH = 32u;

    // Per-depth view registry. Each level holds a growable array of view
    // pointers; views append on allocation via atomic claim-slot + lazy
    // doubling.
    uint32_t  level_count    [MAX_DEPTH];     ///< atomic count of views appended at depth d
    uint32_t  level_capacity [MAX_DEPTH];     ///< current capacity of level_views[d]
    DetAggregateView<LeafContrib<E>>** level_views[MAX_DEPTH];
    uint32_t  level_grow_lock[MAX_DEPTH];     ///< CAS lock for growing level_views[d]

    uint32_t  max_depth;                      ///< atomic max of any registered view's depth

    // Phase-3 output buffer + total. Set at root-cascade drain time.
    E*        out_buf;
    uint64_t  total_leaves;

    // Epilogue plumbing (set when AggregateOpContext is allocated).
    DeterministicAggregateMetadata<E>* meta;
};

/// Chunked linked list of LeafContrib slots used to collect cascades from
/// multiple ctx.subtask calls inside a single recurse body. Mirrors
/// SubtreeChunk in det_reduce_view.cuh — chunks are lazily allocated, each
/// holding up to CAPACITY contributions in spawn-order.
template<typename T>
struct AggregateSubtreeChunk {
    static constexpr uint32_t CAPACITY = 8u;
    LeafContrib<T> slots[CAPACITY];
    AggregateSubtreeChunk<T>* next;
};

/// Per-body subtree accumulator for deterministic_aggregate. One is lazily
/// allocated on the first ctx.subtask call inside a recurse body whose flow
/// has a downstream DETERMINISTIC_AGGREGATE.
///
/// Each ctx.subtask call:
///   - reserves the next chain slot;
///   - bumps `count`;
///   - atomicAdds `pending` by 1 (one more sub-view cascade owed).
/// Each sub-view cascade writes a tagged LeafContrib into its reserved
/// chain slot (data = tagged sub-view pointer, count = sub-view total) and
/// atomicSubs `pending`. The body's DETERMINISTIC_AGGREGATE op release-
/// decrements `pending` once it has written its body slot — that release
/// happens after every ctx.subtask has incremented. Whoever drains
/// `pending` to 0 computes chain_total (sum of chunk slot counts), writes
/// a tagged-chain LeafContrib (data = tagged chain pointer, count =
/// chain_total) into `parent_view->slots()[subtree_slot_idx]`, atomicOrs
/// `parent_view->has_subtree`, atomicSubs `parent_view->pending` by 1
/// (subtree slot claim). The chain and its chunks are NOT freed at drain
/// time — the terminal finalize task walks them and frees as it goes.
template<typename T>
struct AggregateSubtreeChain {
    DetAggregateView<LeafContrib<T>>* parent_view;
    uint64_t                          subtree_slot_idx;  ///< body_slot_idx + 1 in parent_view
    uint32_t                          count;             ///< total ctx.subtask calls; final after body
    uint32_t                          pending;           ///< 1 (body release) + count - settled
    AggregateSubtreeChunk<T>*         head;
    AggregateSubtreeChunk<T>*         tail;
};

/// Lazily ensure `chain` has a slot for the next ctx.subtask call. Returns
/// a pointer to that slot (initialised to LeafContrib{nullptr, 0}). Single-
/// threaded use — each body runs on one tid, and ctx.subtask calls within a
/// body are sequential.
template<typename T>
__device__ inline LeafContrib<T>* aggregate_subtree_chain_reserve_slot(
    AggregateSubtreeChain<T>* chain)
{
    uint32_t n = chain->count++;
    uint32_t in_chunk = n % AggregateSubtreeChunk<T>::CAPACITY;
    AggregateSubtreeChunk<T>* chunk = chain->tail;
    if (in_chunk == 0u) {
        void* cmem = andes::global_malloc(sizeof(AggregateSubtreeChunk<T>));
        if (cmem == nullptr) return nullptr;
        auto* fresh = static_cast<AggregateSubtreeChunk<T>*>(cmem);
        for (uint32_t k = 0; k < AggregateSubtreeChunk<T>::CAPACITY; ++k) {
            fresh->slots[k] = LeafContrib<T>{nullptr, 0};
        }
        fresh->next = nullptr;
        if (chain->head == nullptr) chain->head = fresh;
        else                         chain->tail->next = fresh;
        chain->tail = fresh;
        chunk = fresh;
    }
    return &chunk->slots[in_chunk];
}

// ── Slot tagging ──────────────────────────────────────────────────────────
//
// LeafContrib<E>::data carries a 2-bit tag in its low bits indicating what
// kind of payload the slot refers to. All allocations come from gallatin's
// 16-byte-aligned pool, so the low 4 bits of any pointer are free.
//
// AGG_TAG_INLINE encodes a small scalar value directly in the upper 62 bits
// of the `data` field — no per-leaf allocation, no per-leaf free at finalize.
// Used by the Phase 3 scalar leaf path when `sizeof(E) <= 4` (int, float,
// uint32, etc.). For E that doesn't fit, the leaf falls back to AGG_TAG_LEAF
// with a 1-element global_malloc'd buffer.

inline constexpr uintptr_t AGG_TAG_MASK   = 0x3ull;
inline constexpr uintptr_t AGG_TAG_LEAF   = 0x0ull;
inline constexpr uintptr_t AGG_TAG_VIEW   = 0x1ull;
inline constexpr uintptr_t AGG_TAG_CHAIN  = 0x2ull;
inline constexpr uintptr_t AGG_TAG_INLINE = 0x3ull;

/// Whether an element type fits in the inline-encoded data field. Reserves
/// the low 2 bits for the tag; the remaining 62 bits hold the value. For
/// safety we gate on `sizeof(E) <= 4` (so the cast through uint32_t is
/// unambiguous), covering int / uint32 / float / smaller scalar types.
template<typename E>
struct agg_inline_fits {
    static constexpr bool value = (sizeof(E) <= 4);
};

template<typename E>
__device__ inline E* agg_tag_view(DetAggregateView<LeafContrib<E>>* v) {
    return reinterpret_cast<E*>(
        reinterpret_cast<uintptr_t>(v) | AGG_TAG_VIEW);
}

template<typename E>
__device__ inline E* agg_tag_chain(AggregateSubtreeChain<E>* c) {
    return reinterpret_cast<E*>(
        reinterpret_cast<uintptr_t>(c) | AGG_TAG_CHAIN);
}

template<typename E>
__device__ inline uintptr_t agg_slot_tag(const LeafContrib<E>& s) {
    return reinterpret_cast<uintptr_t>(s.data) & AGG_TAG_MASK;
}

template<typename E>
__device__ inline E* agg_untag_leaf(const LeafContrib<E>& s) {
    return reinterpret_cast<E*>(
        reinterpret_cast<uintptr_t>(s.data) & ~AGG_TAG_MASK);
}

template<typename E>
__device__ inline DetAggregateView<LeafContrib<E>>* agg_untag_view(const LeafContrib<E>& s) {
    return reinterpret_cast<DetAggregateView<LeafContrib<E>>*>(
        reinterpret_cast<uintptr_t>(s.data) & ~AGG_TAG_MASK);
}

template<typename E>
__device__ inline AggregateSubtreeChain<E>* agg_untag_chain(const LeafContrib<E>& s) {
    return reinterpret_cast<AggregateSubtreeChain<E>*>(
        reinterpret_cast<uintptr_t>(s.data) & ~AGG_TAG_MASK);
}

/// Pack a small scalar into the LeafContrib::data field with AGG_TAG_INLINE
/// in the low 2 bits. Caller must verify `agg_inline_fits<E>::value`.
template<typename E>
__device__ inline E* agg_pack_inline(E value) {
    uint32_t bits = 0;
    // Bit-cast the value into a uint32_t. memcpy is the standard idiom for
    // type-punning without UB; the compiler folds it into a register move.
    __builtin_memcpy(&bits, &value, sizeof(E));
    uintptr_t encoded = (static_cast<uintptr_t>(bits) << 2) | AGG_TAG_INLINE;
    return reinterpret_cast<E*>(encoded);
}

/// Inverse of agg_pack_inline. Reads the value out of the slot's data field.
template<typename E>
__device__ inline E agg_unpack_inline(const LeafContrib<E>& s) {
    uintptr_t encoded = reinterpret_cast<uintptr_t>(s.data);
    uint32_t bits = static_cast<uint32_t>(encoded >> 2);
    E value;
    __builtin_memcpy(&value, &bits, sizeof(E));
    return value;
}

/// Sum the chunk-slot counts in `chain`. Called at chain drain time to
/// compute the total element count that the chain represents — written
/// into the parent subtree slot's `count` field alongside the tagged
/// chain pointer.
template<typename E>
__device__ inline uint64_t aggregate_chain_total(AggregateSubtreeChain<E>* chain) {
    uint64_t total = 0;
    AggregateSubtreeChunk<E>* cur = chain->head;
    uint32_t i = 0;
    const uint32_t n = chain->count;
    while (cur != nullptr && i < n) {
        uint32_t in_chunk = n - i;
        if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
            in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
        }
        for (uint32_t k = 0; k < in_chunk; ++k) {
            total += cur->slots[k].count;
        }
        i += in_chunk;
        cur = cur->next;
    }
    return total;
}

template<typename T>
struct DetAggregateView {
    DetAggregateView<T>* parent;          ///< Cascade-up target. nullptr at the root.
                                          ///< Mutually exclusive with parent_chain.
    void*                parent_chain;    ///< AggregateSubtreeChain<E>* (E = element type)
                                          ///< type-erased — when slots_per_child=2 the slot
                                          ///< type T == LeafContrib<E> so the chain's
                                          ///< LeafContrib<E> entries match parent_slot type,
                                          ///< but the chain template is parameterised on E,
                                          ///< not T. nullptr unless this view's cascade
                                          ///< lands in a chain chunk (ctx.subtask spawn).
    T*                   parent_slot;     ///< Where this view's cascade writes its tagged
                                          ///< LeafContrib (data = agg_tag_view(this),
                                          ///< count = view total). Points into parent->slots()
                                          ///< or a chain chunk's slots. nullptr at the root.
    uint32_t*            parent_pending;  ///< atomicSub this after writing parent_slot;
                                          ///< nullptr at the root.
    uint64_t             fanout;          ///< Number of direct children at this spawn site.
    uint32_t             pending;        ///< Starts at fanout * slots_per_child; drains to 0
                                          ///< when every body and (live) subtree slot has settled.
    uint32_t             has_subtree;    ///< 0 until any child writes a subtree slot. atomicOr'd
                                          ///< to 1 by the chain-drain site. Lets the cascade
                                          ///< skip identity subtree slots in the stride-1 case.
    uint32_t             slots_per_child;///< 1 (simple segment: no subtree slot ever written)
                                          ///< or 2 (body + subtree slots, set when the chain
                                          ///< between this spawn site and the downstream
                                          ///< DETERMINISTIC_AGGREGATE may contain RECURSE /
                                          ///< nested FOR_EACH / SUBFLOW / WHILE_LOOP).
    uint32_t             depth;          ///< 0 for root, set at allocation as parent.depth + 1.
                                          ///< Used by Phase 2 per-level materialize dispatch.
    uint64_t             base_offset;    ///< Phase 2 input: set by parent processing as
                                          ///< parent.base_offset + parent.slot_offsets[my_slot].
                                          ///< Phase 2 writes leaves at out_buf[base_offset + ...].
    void*                op_ctx;         ///< AggregateOpContext<E>* (type-erased; only relevant
                                          ///< when slots_per_child == 2 / slot type == LeafContrib<E>).
                                          ///< Inherited from parent at allocation; root allocates.
    uint32_t             _pad;            ///< Pad to keep slot array 8-byte aligned.
    // [fanout * slots_per_child] T slots follow this header in the same allocation.

    __device__ T* slots() {
        return reinterpret_cast<T*>(reinterpret_cast<char*>(this) + sizeof(DetAggregateView<T>));
    }

    __device__ uint64_t slot_count() const {
        return fanout * static_cast<uint64_t>(slots_per_child);
    }

    /**
     * @brief Allocate a DetAggregateView and zero-initialise its slots.
     *
     * Slots are zero-initialised so unwritten slots look like empty
     * LeafContrib{nullptr, 0} contributions to the cascade walker (count==0
     * → skipped). Body slots are written exactly once by the
     * DETERMINISTIC_AGGREGATE leaf handler; subtree slots are written
     * exactly once by a sub-view cascade or chain drain.
     *
     * Defaults match the Phase 1 / Phase 2 root-view shape: no parent,
     * stride-1 layout. Phase 3 spawn sites pass non-null cascade fields.
     */
    static __device__ DetAggregateView<T>* allocate(
        uint64_t fanout,
        DetAggregateView<T>* parent          = nullptr,
        T*                   parent_slot     = nullptr,
        uint32_t*            parent_pending  = nullptr,
        uint32_t             slots_per_child = 1u,
        void*                parent_chain    = nullptr,
        uint32_t             depth           = 0u,
        void*                op_ctx          = nullptr)
    {
        const uint64_t n_slots     = fanout * static_cast<uint64_t>(slots_per_child);
        const uint64_t slot_bytes  = n_slots * sizeof(T);
        const uint64_t total_bytes = sizeof(DetAggregateView<T>) + slot_bytes;
        void* mem = andes::global_malloc(total_bytes);
        if (mem == nullptr) return nullptr;
        auto* v = static_cast<DetAggregateView<T>*>(mem);
        v->parent          = parent;
        v->parent_chain    = parent_chain;
        v->parent_slot     = parent_slot;
        v->parent_pending  = parent_pending;
        v->fanout          = fanout;
        v->pending         = static_cast<uint32_t>(n_slots);
        v->has_subtree     = 0u;
        v->slots_per_child = slots_per_child;
        v->depth           = depth;
        v->base_offset     = 0;
        v->op_ctx          = op_ctx;
        v->_pad            = 0u;
        // Zero the slot bytes so unwritten slots read as LeafContrib{nullptr,0}
        // (or as the zero T for Phase 1 scalar). The walker treats count==0
        // as "skip this slot" — covering both genuinely empty leaves and
        // pre-claimed body slots (e.g. an outer FOR_EACH whose spawning
        // thread has no body value).
        char* raw = reinterpret_cast<char*>(v) + sizeof(DetAggregateView<T>);
        for (uint64_t i = 0; i < slot_bytes; ++i) raw[i] = 0;
        return v;
    }
};

// ── AggregateOpContext registry ops ──────────────────────────────────────
//
// View registration: each stride-2 view (slot type LeafContrib<E>) appends
// itself into `ctx->level_views[depth]` at allocation time. Concurrent
// growth uses a simple CAS-based spinlock per level to handle racing
// resizes; in steady state appends are O(1) (atomicAdd to claim a slot).

template<typename E>
__device__ inline void agg_register_view(
    AggregateOpContext<E>*               ctx,
    DetAggregateView<LeafContrib<E>>*    view,
    uint32_t                             depth)
{
    if (ctx == nullptr) return;  // Phase 1/2 stride-1 views don't register
    if (depth >= AggregateOpContext<E>::MAX_DEPTH) {
        // Out-of-range — caller assumed cascade was bounded; clamp & rely on
        // andes_assert in Phase 2 if we actually hit this view.
        return;
    }
    // Update max_depth atomically.
    atomicMax(&ctx->max_depth, depth);

    // Reserve a slot in level_views[depth]. If capacity insufficient, grow.
    uint32_t idx;
    while (true) {
        idx = atomicAdd(&ctx->level_count[depth], 1u);
        uint32_t cap = ctx->level_capacity[depth];
        if (idx < cap) break;
        // Need to grow. Use spinlock to serialise growth at this level.
        while (atomicCAS(&ctx->level_grow_lock[depth], 0u, 1u) != 0u) {
            __nanosleep(50);
        }
        // Recheck capacity inside lock — someone else may have grown.
        uint32_t cur_cap = ctx->level_capacity[depth];
        if (idx >= cur_cap) {
            uint32_t new_cap = cur_cap == 0 ? 16u : cur_cap * 2u;
            while (new_cap <= idx) new_cap *= 2u;
            void* new_mem = andes::global_malloc(
                static_cast<uint64_t>(new_cap) * sizeof(void*));
            andes_assert(new_mem != nullptr,
                         "agg_register_view: grow alloc failed (depth=", depth,
                         ", new_cap=", new_cap, ")\n");
            auto** new_arr = static_cast<DetAggregateView<LeafContrib<E>>**>(new_mem);
            // Copy old entries.
            auto** old_arr = ctx->level_views[depth];
            for (uint32_t k = 0; k < cur_cap; ++k) new_arr[k] = old_arr[k];
            ctx->level_views[depth]    = new_arr;
            ctx->level_capacity[depth] = new_cap;
            __threadfence();
            if (old_arr != nullptr) andes::global_free(old_arr);
        }
        // Release lock and retry the index-vs-capacity check.
        atomicExch(&ctx->level_grow_lock[depth], 0u);
        // Re-read capacity; if our idx now fits we can store.
        if (idx < ctx->level_capacity[depth]) break;
        // If still out of range (very rare race), loop and re-claim. We
        // accept the wasted index — level_count was bumped already.
        // To keep invariants simple we just continue; this is a benign
        // corner case under heavy contention.
        break;
    }
    if (idx < ctx->level_capacity[depth]) {
        ctx->level_views[depth][idx] = view;
        __threadfence();
    }
}

/// Initialise a freshly-allocated AggregateOpContext. Caller must global_malloc
/// the context struct itself; this fills in the bookkeeping.
template<typename E>
__device__ inline void agg_op_ctx_init(AggregateOpContext<E>* ctx,
                                       DeterministicAggregateMetadata<E>* meta) {
    for (uint32_t d = 0; d < AggregateOpContext<E>::MAX_DEPTH; ++d) {
        ctx->level_count[d]     = 0u;
        ctx->level_capacity[d]  = 0u;
        ctx->level_views[d]     = nullptr;
        ctx->level_grow_lock[d] = 0u;
    }
    ctx->max_depth   = 0u;
    ctx->out_buf     = nullptr;
    ctx->total_leaves = 0;
    ctx->meta        = meta;
}

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_VIEW_CUH
