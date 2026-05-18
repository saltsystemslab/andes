/**
 * @file det_aggregate_join.cuh
 * @brief Cascade primitives for `deterministic_aggregate` Phase 3.
 *
 * When a DetAggregateView's pending drains to 0 (every body slot written
 * and every chain merge settled), the cascade walks the view's slots,
 * concatenates each LeafContrib into a fresh global buffer, and writes
 * the resulting LeafContrib into the parent — either a parent
 * DetAggregateView's subtree slot, or an AggregateSubtreeChain chunk slot
 * (when this view was spawned by ctx.subtask). At the root (parent ==
 * nullptr and parent_chain == nullptr) the concatenated buffer is copied
 * into the result ConcurrentVector and EXTRACT_AGGREGATE_RESULT is queued.
 *
 * The concat is serial (single thread, the last-writer). Mirrors
 * `drain_chain_then_cascade` and the inline-fold path in
 * `det_reduce_join.cuh`; parallelisation parallel to JoinTask is deferred
 * to Phase 3e.
 */

#ifndef ANDES_DET_AGGREGATE_JOIN_CUH
#define ANDES_DET_AGGREGATE_JOIN_CUH

#include <andes/core/det_aggregate_view.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cstdint>

namespace andes {

/// Concatenate one DetAggregateView's body+subtree slots (each of type
/// LeafContrib<E>) into a single freshly allocated buffer. Returns the
/// merged LeafContrib; the per-slot `data` buffers are freed as we go.
/// `out_buf` is nullptr when `out_count == 0`.
template<typename E>
__device__ inline LeafContrib<E> aggregate_view_concat(
    DetAggregateView<LeafContrib<E>>* view)
{
    using SlotT = LeafContrib<E>;
    SlotT* slots = view->slots();
    const uint64_t n_slots = view->slot_count();

    // First pass: total count.
    uint64_t total = 0;
    for (uint64_t i = 0; i < n_slots; ++i) total += slots[i].count;

    if (total == 0) {
        // Free per-slot buffers (defensive — should all be nullptr).
        for (uint64_t i = 0; i < n_slots; ++i) {
            if (slots[i].data != nullptr) andes::global_free(slots[i].data);
        }
        return LeafContrib<E>{nullptr, 0};
    }

    void* buf_mem = andes::global_malloc(total * sizeof(E));
    andes_assert(buf_mem != nullptr,
                 "aggregate_view_concat: result buffer alloc failed (total=", total, ")\n");
    E* buf = static_cast<E*>(buf_mem);

    // Second pass: copy slot contributions in spawn order, free per-slot.
    uint64_t off = 0;
    for (uint64_t i = 0; i < n_slots; ++i) {
        const SlotT& s = slots[i];
        for (uint64_t j = 0; j < s.count; ++j) {
            buf[off + j] = s.data[j];
        }
        off += s.count;
        if (s.data != nullptr) andes::global_free(s.data);
    }
    return LeafContrib<E>{buf, total};
}

/// Concatenate one AggregateSubtreeChain's chunk slots (each holding a
/// LeafContrib<E> from a sub-view cascade) into a single fresh buffer.
/// Chunks and their per-slot `data` buffers are freed as we go.
template<typename E>
__device__ inline LeafContrib<E> aggregate_chain_concat(
    AggregateSubtreeChain<E>* chain)
{
    // First pass: total count.
    uint64_t total = 0;
    {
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
    }

    if (total == 0) {
        // Walk and free chunks + any (empty) per-slot data.
        AggregateSubtreeChunk<E>* cur = chain->head;
        while (cur != nullptr) {
            for (uint32_t k = 0; k < AggregateSubtreeChunk<E>::CAPACITY; ++k) {
                if (cur->slots[k].data != nullptr) andes::global_free(cur->slots[k].data);
            }
            auto* next = cur->next;
            andes::global_free(cur);
            cur = next;
        }
        return LeafContrib<E>{nullptr, 0};
    }

    void* buf_mem = andes::global_malloc(total * sizeof(E));
    andes_assert(buf_mem != nullptr,
                 "aggregate_chain_concat: result buffer alloc failed (total=", total, ")\n");
    E* buf = static_cast<E*>(buf_mem);

    // Second pass: copy + free chunks.
    uint64_t off = 0;
    {
        AggregateSubtreeChunk<E>* cur = chain->head;
        uint32_t i = 0;
        const uint32_t n = chain->count;
        while (cur != nullptr && i < n) {
            uint32_t in_chunk = n - i;
            if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
                in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
            }
            for (uint32_t k = 0; k < in_chunk; ++k) {
                const auto& s = cur->slots[k];
                for (uint64_t j = 0; j < s.count; ++j) buf[off + j] = s.data[j];
                off += s.count;
                if (s.data != nullptr) andes::global_free(s.data);
            }
            i += in_chunk;
            auto* next = cur->next;
            andes::global_free(cur);
            cur = next;
        }
    }
    return LeafContrib<E>{buf, total};
}

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_JOIN_CUH
