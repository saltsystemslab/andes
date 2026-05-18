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

/// Per-leaf contribution descriptor used by the Phase 2 (variable-count)
/// path. Each leaf allocates a small global buffer holding its 0..K
/// elements and stamps (data, count) into its slot. The cascade's
/// last-writer finalisation walks slots in spawn-index order, push_backs
/// each (data, count) into the output ConcurrentVector, and frees the
/// per-leaf buffer.
///
/// For the Phase 1 single-value-per-leaf path, slots store the scalar T
/// directly (DetAggregateView<T>); this struct is only used when the
/// upstream `deterministic_aggregate(F)` lambda returns a LocalVector<T>*.
template<typename T>
struct LeafContrib {
    T*       data;   ///< global-memory buffer of `count` Ts, owned by this slot
    uint64_t count;  ///< number of elements at `data`
};

template<typename T>
struct DetAggregateView {
    DetAggregateView<T>* parent;         ///< Cascade-up target. nullptr at the root.
    T*                   parent_slot;    ///< Where this view's cascade writes up — points
                                          ///< into parent->slots(). nullptr at the root.
    uint32_t*            parent_pending; ///< atomicSub this after writing parent_slot;
                                          ///< nullptr at the root.
    uint64_t             fanout;         ///< Number of direct children at this spawn site.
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
        DetAggregateView<T>* parent         = nullptr,
        T*                   parent_slot    = nullptr,
        uint32_t*            parent_pending = nullptr,
        uint32_t             slots_per_child = 1u)
    {
        const uint64_t n_slots     = fanout * static_cast<uint64_t>(slots_per_child);
        const uint64_t slot_bytes  = n_slots * sizeof(T);
        const uint64_t total_bytes = sizeof(DetAggregateView<T>) + slot_bytes;
        void* mem = andes::global_malloc(total_bytes);
        if (mem == nullptr) return nullptr;
        auto* v = static_cast<DetAggregateView<T>*>(mem);
        v->parent          = parent;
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
        return v;
    }
};

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_VIEW_CUH
