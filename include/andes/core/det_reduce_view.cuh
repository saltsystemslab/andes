// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file det_reduce_view.cuh
 * @brief Per-spawn-site view array for deterministic_reduce.
 *
 * Each FOR_EACH or ctx.subtask spawn site allocates one DetView<T> from
 * global_malloc. The view holds:
 *   - a slot array sized to 2 × fanout (body slot at 2k, subtree slot at 2k+1
 *     for each direct child k),
 *   - a pending counter draining from 2 × fanout to 0 as slots are written,
 *   - back-pointers (parent_slot, parent_pending, parent) so the eventual
 *     fold can cascade its result one level up.
 *
 * Why two slots per child:
 *   - The child's body return value writes to slot[2k].
 *   - If the child spawns subtasks via ctx.subtask, that creates a sub-DetView
 *     whose fold result writes to slot[2k+1].
 *   - Body and subtree slots are distinct, so the two writes never race —
 *     no atomicCAS-loop merge required, and slot-index order is preserved for
 *     non-commutative associative combines.
 *
 * Root view: a top-level DetView has parent == nullptr. Its fold writes
 * directly into the reducer metadata's accumulator and triggers
 * EXTRACT_REDUCER_RESULT.
 */

#ifndef ANDES_DET_REDUCE_VIEW_CUH
#define ANDES_DET_REDUCE_VIEW_CUH

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cstdint>

namespace andes {

/// Maximum slots a single child can consume at a spawn site:
///   - 1 body slot (the child's return value)
///   - 1 subtree slot (where chain merges / nested-spawn cascades land)
/// Multiple ctx.subtask calls within a single body are accumulated through a
/// dynamically-allocated SubtreeChain (declared below) whose final fold is
/// written into this single subtree slot. That way the parent_view layout
/// stays compact even for bodies that spawn arbitrarily many subtasks.
///
/// Spawn sites whose downstream chain can't write any subtree slot (a FOR_EACH
/// whose remaining chain only contains TRANSFORM/FILTER/CARRY/READD/DET_REDUCE
/// — no RECURSE, no nested FOR_EACH, no SUBFLOW, no WHILE_LOOP) allocate with
/// `slots_per_child=1` instead, halving slot memory + write traffic. See
/// DetView::slots_per_child below.
static constexpr uint32_t SLOTS_PER_CHILD = 2u;

template<typename T>
struct DetView;

/// Lazy chunked linked list that collects per-call sub-DetView folds when a
/// body makes multiple ctx.subtask calls. Chunks are allocated via
/// global_malloc the first time a slot in that chunk is needed.
template<typename T>
struct SubtreeChunk {
    static constexpr uint32_t CAPACITY = 8u;
    T slots[CAPACITY];
    SubtreeChunk<T>* next;
};

/// Per-body subtree accumulator, allocated lazily on the first ctx.subtask
/// call inside a body. Each subsequent ctx.subtask call:
///   - allocates a slot in the chunked chain (lazy chunk allocation);
///   - bumps `count`;
///   - atomicAdds `pending` by 1 — one more sub-DetView fold owed.
/// Each sub-DetView fold writes to its chain slot and atomicSubs `pending`.
/// The body's DETERMINISTIC_REDUCE op atomicSubs `pending` by 1 once it has
/// written the body slot — that "release" happens after all ctx.subtask
/// increments are done. Whoever drains `pending` to 0 walks the chain in
/// slot order, folds, writes the result into parent_view.slots()[subtree_slot],
/// atomicSubs parent_view.pending by 1 (claim subtree slot), and frees the
/// chain memory.
template<typename T>
struct SubtreeChain {
    DetView<T>*       parent_view;
    uint64_t          subtree_slot_idx;  ///< body_slot_idx + 1 in parent_view
    uint32_t          count;             ///< total ctx.subtask calls; final after body
    uint32_t          pending;           ///< 1 (body release) + count - settled
    SubtreeChunk<T>*  head;
    SubtreeChunk<T>*  tail;
    T                 identity;
};

template<typename T>
struct DetView {
    DetView<T>*       parent;          ///< Cascade-up target. Mutually exclusive with parent_chain.
                                       ///< nullptr when this view's parent slot lives in a SubtreeChain
                                       ///< or when this view is the root.
    SubtreeChain<T>*  parent_chain;    ///< When non-null, parent_slot points into this chain's chunks
                                       ///< and parent_pending == &parent_chain->pending. The JoinTask
                                       ///< terminal cascade kicks the chain merge instead of spawning
                                       ///< another JoinTask up the DetView ladder.
    T*                parent_slot;     ///< where my fold writes up; for root: &meta->reducer.accumulator
    uint32_t*         parent_pending;  ///< atomicSub this after writing parent_slot; nullptr for root
    uint64_t          fanout;          ///< number of direct children at this spawn site
    uint32_t          pending;         ///< starts at fanout * slots_per_child; drains to 0 when settled
    uint32_t          has_subtree;     ///< 0 until any child writes its subtree slot via chain merge;
                                       ///< atomicOr'd to 1 by chain-drain sites. When 0 at fold time
                                       ///< the cascade can skip the (identity-only) subtree slots and
                                       ///< fold body slots with stride 2 — halves work for for_each
                                       ///< pipelines where no body calls ctx.subtask.
    uint32_t          slots_per_child; ///< 1 or 2 — set at allocate time. 1 when the segment between
                                       ///< this spawn site and the downstream DETERMINISTIC_REDUCE is
                                       ///< statically known to never write a subtree slot (no RECURSE
                                       ///< / nested FOR_EACH / SUBFLOW / WHILE_LOOP). 2 otherwise.
    uint32_t          _pad;            ///< pad to keep slot array 8-byte aligned for T up to 8 bytes
    // [fanout * slots_per_child] T slots follow this header in the same allocation.

    __device__ T* slots() {
        return reinterpret_cast<T*>(reinterpret_cast<char*>(this) + sizeof(DetView<T>));
    }

    __device__ uint64_t slot_count() const {
        return fanout * static_cast<uint64_t>(slots_per_child);
    }

    /**
     * @brief Allocate a DetView and initialise all slots to `identity`.
     *
     * `parent` may be nullptr to mark this view as the root (its fold result
     * writes directly into the reducer metadata's accumulator). `parent_slot`
     * is the address in `parent->slots()` where this view's fold lands, and
     * `parent_pending` is the address of `parent->pending` to atomicSub when
     * writing finishes — or nullptr at the root. `slots_per_child` defaults
     * to the conservative `SLOTS_PER_CHILD` (= 2); pass 1 only when the
     * caller has statically established no child of this spawn site will
     * ever write a subtree slot.
     */
    static __device__ DetView<T>* allocate(uint64_t fanout,
                                            DetView<T>* parent,
                                            T* parent_slot,
                                            uint32_t* parent_pending,
                                            T identity,
                                            SubtreeChain<T>* parent_chain = nullptr,
                                            uint32_t slots_per_child = SLOTS_PER_CHILD) {
        const uint64_t n_slots = fanout * static_cast<uint64_t>(slots_per_child);
        const uint64_t slot_bytes = n_slots * sizeof(T);
        const uint64_t total_bytes = sizeof(DetView<T>) + slot_bytes;
        void* mem = andes::global_malloc(total_bytes);
        if (mem == nullptr) return nullptr;
        auto* v = static_cast<DetView<T>*>(mem);
        v->parent           = parent;
        v->parent_chain     = parent_chain;
        v->parent_slot      = parent_slot;
        v->parent_pending   = parent_pending;
        v->fanout           = fanout;
        v->pending          = static_cast<uint32_t>(n_slots);
        v->has_subtree      = 0;
        v->slots_per_child  = slots_per_child;
        v->_pad             = 0;
        T* s = v->slots();
        for (uint64_t i = 0; i < n_slots; ++i) {
            s[i] = identity;
        }
        return v;
    }
};

/// Lazily ensure `chain` has a slot for the next ctx.subtask call and
/// return a pointer to that slot. Single-threaded use only (each body is
/// invoked on one tid; ctx.subtask calls within a body run sequentially).
/// `chain->count` increases by 1; chunks are allocated via global_malloc
/// when the previous one is full. Returns nullptr on allocation failure
/// (the caller is responsible for asserting).
template<typename T>
__device__ inline T* subtree_chain_reserve_slot(SubtreeChain<T>* chain) {
    uint32_t n = chain->count++;
    uint32_t in_chunk = n % SubtreeChunk<T>::CAPACITY;
    SubtreeChunk<T>* chunk = chain->tail;
    if (in_chunk == 0u) {
        void* cmem = andes::global_malloc(sizeof(SubtreeChunk<T>));
        if (cmem == nullptr) return nullptr;
        auto* fresh = static_cast<SubtreeChunk<T>*>(cmem);
        for (uint32_t k = 0; k < SubtreeChunk<T>::CAPACITY; ++k) {
            fresh->slots[k] = chain->identity;
        }
        fresh->next = nullptr;
        if (chain->head == nullptr) chain->head = fresh;
        else                        chain->tail->next = fresh;
        chain->tail = fresh;
        chunk = fresh;
    }
    return &chunk->slots[in_chunk];
}

}  // namespace andes

#endif  // ANDES_DET_REDUCE_VIEW_CUH
