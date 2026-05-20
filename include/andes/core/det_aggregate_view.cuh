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

/// Per-leaf / per-subtree contribution descriptor.
///
/// In Phase 1 (stride-1 simple segment, scalar lambda return) slots store
/// the scalar T directly — `LeafContrib` isn't used.
///
/// In Phase 2 (stride-1, variable-count lambda return) and Phase 3
/// (stride-2 with recurse / nested for_each / subflow / while_loop), every
/// slot stores a LeafContrib<T>:
///   - body slot at index 2k: the leaf's contribution buffer (per-leaf
///     `data` allocation owned by the slot).
///   - subtree slot at index 2k+1: the concatenated contribution rolled
///     up from any ctx.subtask cascade rooted at body k.
///   - chain chunk slots: each ctx.subtask call's cascade lands one
///     LeafContrib in a chunk slot; the chain drain concatenates them in
///     call order and writes a single LeafContrib into the parent's
///     subtree slot.
template<typename T>
struct LeafContrib {
    T*       data;   ///< global-memory buffer of `count` Ts, owned by this slot
    uint64_t count;  ///< number of elements at `data`
};

/// Trait — is the slot type a LeafContrib<E>? Used in DetAggregateView::allocate
/// to conditionally sentinel-init body-slot counts (only meaningful for the
/// Phase 3 stride-2 layout, where the slot type is always LeafContrib<E>).
template<typename T>
struct is_leaf_contrib : std::false_type {};
template<typename E>
struct is_leaf_contrib<LeafContrib<E>> : std::true_type {};

template<typename T>
struct DetAggregateView;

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
/// Each sub-view cascade writes its concatenated LeafContrib into its
/// reserved chain slot and atomicSubs `pending`. The body's
/// DETERMINISTIC_AGGREGATE op release-decrements `pending` once it has
/// written the body slot — that release happens after every ctx.subtask
/// has incremented. Whoever drains `pending` to 0 walks chunks in spawn
/// order, concatenates all chunk-slot LeafContribs into one fresh global
/// buffer, writes the resulting LeafContrib into
/// `parent_view->slots()[subtree_slot_idx]`, atomicOrs `parent_view->has_subtree`,
/// atomicSubs `parent_view->pending` by 1 (subtree slot claim), and frees
/// the chain memory plus the per-chunk-slot data buffers.
template<typename T>
struct AggregateSubtreeChain {
    // The parent view is always stride-2 with slot type LeafContrib<T>:
    // chains are only allocated under recurse bodies (which force stride-2),
    // and the chain's drain writes a LeafContrib<T> into parent_view->slots()
    // at subtree_slot_idx.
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
    T*                   parent_slot;     ///< Where this view's cascade writes its
                                          ///< concatenated contribution. Points into
                                          ///< parent->slots() or a chain chunk's slots.
                                          ///< nullptr at the root.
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
     * Slots are written exactly once each (body slots by the
     * DETERMINISTIC_AGGREGATE leaf handler, subtree slots by the cascade
     * from a nested view) so the initial slot values don't affect
     * correctness — but we zero them so unwritten slots look like empty
     * LeafContrib{nullptr, 0} contributions and so memory-safety tooling
     * stays quiet.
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
        void*                parent_chain    = nullptr)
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
        v->_pad            = 0u;
        // Best-effort zero of the slot bytes. The handler will overwrite
        // every body slot before the cascade reads it; subtree slots stay
        // zeroed (LeafContrib{nullptr, 0}) when has_subtree==0.
        char* raw = reinterpret_cast<char*>(v) + sizeof(DetAggregateView<T>);
        for (uint64_t i = 0; i < slot_bytes; ++i) raw[i] = 0;

        // Step 2 of the Phase 3e race diagnosis: for stride-2 views,
        // initialise body-slot counts to the sentinel ~0u so the cascade
        // reader can spin past UINT64_MAX-valued slots (= "writer has not
        // yet committed visibly") instead of incorrectly reading them as
        // empty. The slot type T is `LeafContrib<E>` when slots_per_child
        // == 2 (enforced by the FOR_EACH spawn site). Subtree slots (odd
        // index) stay at count==0 — a subtree-less body legitimately has
        // no subtree contribution and the cascade reads 0 as "empty".
        // See docs/issues/phase3e-cascade-race-diagnosis-plan.md Step 2.
        if constexpr (is_leaf_contrib<T>::value) {
            if (slots_per_child == 2u) {
                T* s = v->slots();
                for (uint64_t k = 0; k < fanout; ++k) {
                    s[2 * k].count = ~uint64_t{0};   // body slot — must be written
                }
            }
        }
        return v;
    }
};

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_VIEW_CUH
