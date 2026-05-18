/**
 * @file det_aggregate_view.cuh
 * @brief Per-spawn-site view array for `deterministic_aggregate`.
 *
 * Phase 1 shape (1 element per leaf, no recurse): each FOR_EACH spawn site
 * with a downstream DETERMINISTIC_AGGREGATE allocates one DetAggregateView<T>
 * sized to `fanout` body slots. Each leaf's transform-style F lands a single
 * T into its slot at index `logical_tid`. After every leaf settles, the
 * cascade walks slots in slot-index order and copies them into a freshly
 * allocated ConcurrentVector<T> exposed via DeterministicAggregateMetadata.
 *
 * Determinism contract: the output vector's element at index k is exactly
 * the value F produced for spawn-position k. Across runs the vector is a
 * bitwise-identical permutation of the inputs — i.e. the same permutation
 * every run.
 *
 * Variable-count contributions per leaf and recurse-spawned subtree slots
 * (Phase 2 / Phase 3) will extend this layout; for now the slot array is
 * flat (one slot per leaf) and there is no SubtreeChain analogue.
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
    uint64_t fanout;    ///< number of direct children at this spawn site
    uint32_t pending;   ///< starts at fanout; drains to 0 when every leaf has written
    uint32_t _pad;
    // [fanout] T slots follow this header in the same allocation.

    __device__ T* slots() {
        return reinterpret_cast<T*>(reinterpret_cast<char*>(this) + sizeof(DetAggregateView<T>));
    }

    __device__ uint64_t slot_count() const { return fanout; }

    /**
     * @brief Allocate a DetAggregateView and zero-initialise its slots.
     *
     * Slots are written exactly once each (by the DETERMINISTIC_AGGREGATE
     * handler on the corresponding leaf), so the initial slot values don't
     * actually affect correctness — but we zero them to keep memory-safety
     * tooling (poison, sanitizer) happy when something goes wrong upstream
     * and a slot is left unwritten.
     */
    static __device__ DetAggregateView<T>* allocate(uint64_t fanout) {
        const uint64_t slot_bytes = fanout * sizeof(T);
        const uint64_t total_bytes = sizeof(DetAggregateView<T>) + slot_bytes;
        void* mem = andes::global_malloc(total_bytes);
        if (mem == nullptr) return nullptr;
        auto* v = static_cast<DetAggregateView<T>*>(mem);
        v->fanout  = fanout;
        v->pending = static_cast<uint32_t>(fanout);
        v->_pad    = 0;
        // Best-effort zero of the slot bytes. The handler will overwrite
        // every slot before the cascade reads it.
        char* raw = reinterpret_cast<char*>(v) + sizeof(DetAggregateView<T>);
        for (uint64_t i = 0; i < slot_bytes; ++i) raw[i] = 0;
        return v;
    }
};

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_VIEW_CUH
