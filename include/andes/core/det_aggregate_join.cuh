// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file det_aggregate_join.cuh
 * @brief Cascade primitives for `deterministic_aggregate` Phase 3.
 *
 * Design (deferred-flatten):
 *
 *   - The cascade is **signal-only**. When a view's pending drains to 0
 *     the last-writer thread writes a single tagged LeafContrib slot into
 *     its parent (or chain chunk) — `{agg_tag_view(view), view_total}` —
 *     atomicSubs the parent's pending, and either stops or continues the
 *     cascade up. No data concatenation, no per-level allocation. Sub-
 *     views and chains stay alive after their cascade fires; the terminal
 *     finalize task walks them and frees as it goes.
 *
 *   - Cascade parallelism is **across siblings**: each subtree's last
 *     leaf does its own constant-work cascade-up in parallel with other
 *     subtrees' last leaves. No per-level spawn, so no cross-kernel race
 *     surface inside the cascade.
 *
 *   - At root (when root.pending hits 0), the drainer thread inline:
 *       1. Sums root slot counts → total elements.
 *       2. Allocates `out_buf[total]` and a `prefix_offsets[n_slots+1]`
 *          array indexed by root-slot.
 *       3. Submits `AggregateFinalizeTask` with TILE=256 threads.
 *
 *   - `AggregateFinalizeTask` runs in a subsequent kernel (queued via
 *     `executor->submit`, deferred to the next round's process_tasks_kernel
 *     — kernel-launch ordering provides full memory visibility against
 *     all cascade writes from the producer kernel). Each thread takes a
 *     stride-TILE slice of root slots, walks its subtrees depth-first,
 *     and copies each leaf's data directly into `out_buf` at its known
 *     deterministic offset. Frees per-leaf buffers, sub-views, and chain
 *     chunks as the walk consumes them. Thread 0 epilogue allocates the
 *     result CV, bulk_inits from out_buf, and queues
 *     EXTRACT_AGGREGATE_RESULT.
 *
 * Why this avoids the old `AggregateConcatTask` race:
 *   The old task read slots written by *many* producers in a prior kernel
 *   and relied on paired __threadfence + atomicSub for cross-kernel
 *   visibility. The new finalize task reads `prefix_offsets[]` and root
 *   slot tags that were written by *one* producer (the inline drainer)
 *   immediately before the queue enqueue — single-producer handoff
 *   through the executor queue is race-free by construction. Deeper
 *   slots are reached only through tagged pointers that the drainer
 *   already observed in the previous kernel (so their writes are stable
 *   under kernel-launch ordering when the finalize task runs).
 */

#ifndef ANDES_DET_AGGREGATE_JOIN_CUH
#define ANDES_DET_AGGREGATE_JOIN_CUH

#include <andes/core/det_aggregate_view.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/operations/reduce.cuh>   // DeterministicAggregateMetadata<T>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include <cstdint>

namespace andes {

// Forward declaration: defined below.
template<typename E, typename TaskPathType, size_t ContinuationIndex,
         typename InitialArgsTuple, typename CurrentArgsPack, typename ExecutorType>
struct AggregateFinalizeTask;

// Forward declaration: defined below.
template<typename E>
__device__ inline void agg_walk_and_copy(const LeafContrib<E>& slot, E* dst);

/// Walk a finalised sub-view depth-first, copying leaf data into `dst`
/// and freeing sub-allocations as we go. Caller has already accounted
/// for the `view_total` elements at `dst` (no offset bumping needed; the
/// walker fills `dst[0 .. view_total-1]` exactly).
template<typename E>
__device__ inline void agg_walk_view(DetAggregateView<LeafContrib<E>>* view, E* dst) {
    LeafContrib<E>* slots = view->slots();
    const uint64_t n_slots = view->slot_count();
    uint64_t off = 0;
    for (uint64_t i = 0; i < n_slots; ++i) {
        const LeafContrib<E>& s = slots[i];
        if (s.count == 0) continue;
        agg_walk_and_copy<E>(s, dst + off);
        off += s.count;
    }
    andes::global_free(view);
}

/// Walk a finalised chain depth-first. Each chunk slot's payload is a
/// tagged sub-view (because chains only ever hold sub-view cascades from
/// ctx.subtask) — but we go through the generic walk_and_copy to keep
/// the code symmetric and defensive.
template<typename E>
__device__ inline void agg_walk_chain(AggregateSubtreeChain<E>* chain, E* dst) {
    AggregateSubtreeChunk<E>* cur = chain->head;
    uint32_t i = 0;
    const uint32_t n = chain->count;
    uint64_t off = 0;
    while (cur != nullptr && i < n) {
        uint32_t in_chunk = n - i;
        if (in_chunk > AggregateSubtreeChunk<E>::CAPACITY) {
            in_chunk = AggregateSubtreeChunk<E>::CAPACITY;
        }
        for (uint32_t k = 0; k < in_chunk; ++k) {
            const LeafContrib<E>& s = cur->slots[k];
            if (s.count == 0) continue;
            agg_walk_and_copy<E>(s, dst + off);
            off += s.count;
        }
        i += in_chunk;
        auto* next = cur->next;
        andes::global_free(cur);
        cur = next;
    }
    andes::global_free(chain);
}

/// Dispatch on a slot's tag. Writes `slot.count` elements starting at
/// `dst`. Frees the slot's backing allocation (leaf buffer, sub-view, or
/// chain) as part of consuming it. AGG_TAG_INLINE slots have no backing
/// allocation; the value is unpacked directly from the slot.
template<typename E>
__device__ inline void agg_walk_and_copy(const LeafContrib<E>& slot, E* dst) {
    const uintptr_t tag = agg_slot_tag<E>(slot);
    if (tag == AGG_TAG_LEAF) {
        E* src = agg_untag_leaf<E>(slot);
        const uint64_t c = slot.count;
        for (uint64_t j = 0; j < c; ++j) dst[j] = src[j];
        if (src != nullptr) andes::global_free(src);
    } else if (tag == AGG_TAG_VIEW) {
        agg_walk_view<E>(agg_untag_view<E>(slot), dst);
    } else if (tag == AGG_TAG_CHAIN) {
        agg_walk_chain<E>(agg_untag_chain<E>(slot), dst);
    } else if (tag == AGG_TAG_INLINE) {
        // Single-value inline encoding (count is always 1 for INLINE).
        dst[0] = agg_unpack_inline<E>(slot);
    } else {
        andes_assert(false, "agg_walk_and_copy: unknown slot tag\n");
    }
}

/// Cascade entry point. Called by the DET_AGGREGATE leaf handler (Phase 3
/// stride-2 path) when a view's pending just drained. Walks the cascade
/// UP, propagating tagged slot writes. At root, computes prefix offsets
/// and submits the AggregateFinalizeTask which does all data movement in
/// parallel in a subsequent kernel.
template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
__device__ inline void aggregate_cascade_finalize(
    DetAggregateView<LeafContrib<E>>*        view,
    DeterministicAggregateMetadata<E>*       meta,
    std::remove_reference_t<TaskPathType>*   task_path_ptr,
    ExecutorType*                            executor,
    CurrentArgsPack                          init_args,
    ReducerMetadataBase*                     reducer_ptr,
    void*                                    future_ptr,
    void*                                    carry_ptr,
    ReducerMetadataBase*                     parent_reducer_ptr,
    bool                                     /*is_first*/,
    bool                                     guaranteed_first,
    uint32_t                                 round)
{
    using SlotT = LeafContrib<E>;
    DetAggregateView<SlotT>* cur_view = view;

    while (true) {
        // Consumer-side fence: cur_view's pending atomicSub returned prev==1
        // above, which pairs with each producer's __threadfence+atomicSub.
        // All slot writes in cur_view are guaranteed visible to us here.
        __threadfence();

        SlotT* slots = cur_view->slots();
        const uint64_t n_slots = cur_view->slot_count();

        // Compute this view's element total — sum of slot counts. Each
        // slot's count is correct because it was set by either a leaf
        // handler (Phase 3 scalar wrap or Phase 2 vec — both write count
        // last) or a sub-view cascade (which wrote tagged-view{count})
        // or a chain drain (which wrote tagged-chain{count}).
        uint64_t total = 0;
        for (uint64_t i = 0; i < n_slots; ++i) total += slots[i].count;

        // Cascade up: write tagged slot into parent / chain chunk, atomicSub.
        auto* parent_view    = cur_view->parent;
        auto* parent_chain_v = static_cast<AggregateSubtreeChain<E>*>(cur_view->parent_chain);
        auto* parent_slot    = cur_view->parent_slot;
        auto* parent_pending = cur_view->parent_pending;

        if (parent_chain_v != nullptr) {
            // Write tagged-view into the chain chunk slot. Don't free
            // cur_view — the finalize task will.
            *parent_slot = SlotT{agg_tag_view<E>(cur_view), total};
            __threadfence();
            uint32_t prev = atomicSub(&parent_chain_v->pending, 1u);
            if (prev != 1u) return;  // someone else will drive cascade from here
            // Chain drained — write tagged-chain into grandparent subtree slot.
            __threadfence();
            auto* gp_view = parent_chain_v->parent_view;
            uint64_t gp_subtree_idx = parent_chain_v->subtree_slot_idx;
            uint64_t chain_total = aggregate_chain_total<E>(parent_chain_v);
            gp_view->slots()[gp_subtree_idx] = SlotT{
                agg_tag_chain<E>(parent_chain_v), chain_total
            };
            atomicOr(&gp_view->has_subtree, 1u);
            __threadfence();
            uint32_t gp_prev = atomicSub(&gp_view->pending, 1u);
            if (gp_prev != 1u) return;
            cur_view = gp_view;
        } else if (parent_view != nullptr) {
            // Write tagged-view into parent's slot. Don't free cur_view.
            *parent_slot = SlotT{agg_tag_view<E>(cur_view), total};
            __threadfence();
            uint32_t prev = atomicSub(parent_pending, 1u);
            if (prev != 1u) return;
            cur_view = parent_view;
        } else {
            // ROOT — drainer thread does the inline prefix-sum pass and
            // submits the parallel finalize task.

            // Compute prefix offsets and allocate output buffer. For the
            // empty-result case (total==0), skip the task and just queue
            // an empty CV continuation inline.
            if (total == 0) {
                void* vec_mem = andes::global_malloc(sizeof(DetAggResult<E>));
                andes_assert(vec_mem != nullptr,
                             "aggregate_cascade_finalize: DetAggResult alloc failed (empty)\n");
                auto* vec = new (vec_mem) DetAggResult<E>{nullptr, 0};
                meta->vector = vec;
                __threadfence();
                // Free the root view (it has no leaves to walk).
                andes::global_free(cur_view);

                auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                    make_arg_pack(vec),
                    reducer_ptr, future_ptr, carry_ptr,
                    parent_reducer_ptr, guaranteed_first);
                andes_assert(next_task != nullptr,
                             "aggregate_cascade_finalize: continuation alloc failed (empty)\n");
                next_task->det_view_array     = nullptr;
                next_task->det_view_slot_idx  = 0;
                next_task->det_subtask_count  = 0;
                next_task->det_subtask_chain  = nullptr;
                next_task->det_aggregate_view = nullptr;
                executor->defer(next_task);
                return;
            }

            // Allocate output buffer.
            void* obm = andes::global_malloc(total * sizeof(E));
            andes_assert(obm != nullptr,
                         "aggregate_cascade_finalize: out_buf alloc failed (total=", total, ")\n");
            E* out_buf = static_cast<E*>(obm);

            // Allocate prefix-offset array (n_slots entries — offset for
            // each root slot). Single-thread linear scan; bounded by
            // fanout*2 so cheap (e.g. 2048 for LargeRoot).
            void* pm = andes::global_malloc(n_slots * sizeof(uint64_t));
            andes_assert(pm != nullptr,
                         "aggregate_cascade_finalize: prefix array alloc failed (n_slots=", n_slots, ")\n");
            uint64_t* prefix = static_cast<uint64_t*>(pm);
            {
                uint64_t off = 0;
                for (uint64_t i = 0; i < n_slots; ++i) {
                    prefix[i] = off;
                    off += slots[i].count;
                }
            }

            // Spawn the parallel finalize task. It walks root subtrees in
            // parallel (TILE threads × stride-TILE slot slicing), copies
            // leaf data, frees the tree, bulk_inits the result CV, and
            // queues the continuation.
            using TaskT = AggregateFinalizeTask<E, TaskPathType, ContinuationIndex,
                                                InitialArgsTuple, CurrentArgsPack, ExecutorType>;
            void* mem = andes::global_malloc(sizeof(TaskT));
            andes_assert(mem != nullptr,
                         "aggregate_cascade_finalize: AggregateFinalizeTask alloc failed\n");
            auto* task = new (mem) TaskT(
                cur_view, out_buf, prefix, total,
                meta, task_path_ptr, executor, init_args, guaranteed_first);
            task->reducer_ptr        = reducer_ptr;
            task->future_ptr         = future_ptr;
            task->carry_ptr          = carry_ptr;
            task->parent_reducer_ptr = parent_reducer_ptr;
            __threadfence();
            executor->submit(task, round);
            return;
        }
    }
}

/// Single-block multi-threaded task that walks the finalised cascade tree
/// in parallel and copies leaf data into the pre-allocated output buffer.
///
/// Each thread takes a stride-TILE slice of the ROOT view's slots. For
/// each assigned slot it recursively walks the slot's subtree (sub-view
/// or chain) depth-first, copying leaf data into `out_buf` at the slot's
/// known prefix offset, and freeing per-leaf buffers / sub-views / chain
/// chunks as it goes. Per-thread cost is balanced when the tree is wide
/// at the root (the typical workload).
///
/// Thread-0 epilogue allocates the result ConcurrentVector, bulk_inits it
/// from out_buf, sets meta->vector, frees out_buf + prefix + root view,
/// and queues EXTRACT_AGGREGATE_RESULT.
template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct AggregateFinalizeTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;
    static constexpr uint32_t TILE = 256;

    DetAggregateView<LeafContrib<E>>*   root;
    E*                                  out_buf;
    uint64_t*                           prefix;     ///< [n_slots]; offsets per root slot
    uint64_t                            total;
    DeterministicAggregateMetadata<E>*  meta;
    CleanTaskPathType*                  task_path_ptr;
    ExecutorType*                       executor;
    CurrentArgsPack                     init_args;
    bool                                guaranteed_first;

    __device__ AggregateFinalizeTask(
        DetAggregateView<LeafContrib<E>>* r,
        E* ob,
        uint64_t* pf,
        uint64_t tot,
        DeterministicAggregateMetadata<E>* m,
        CleanTaskPathType* tp,
        ExecutorType* exec,
        CurrentArgsPack args,
        bool gf)
        // One logical task instance, TILE threads. process_tasks_kernel
        // computes logical_tid = internal_tid / block_size and block_id =
        // internal_tid % block_size, so we get one run() invocation per
        // thread with logical_tid=0 and block_id=0..TILE-1.
        : GpuTaskBase(1u, TILE),
          root(r), out_buf(ob), prefix(pf), total(tot),
          meta(m), task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggregateFinalizeTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggregateFinalizeTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*allocator*/, uint32_t /*round*/,
                        uint64_t /*logical_tid*/, uint32_t block_id) override {
        const uint32_t t = block_id;

        LeafContrib<E>* slots = root->slots();
        const uint64_t n_slots = root->slot_count();

        // Phase 1: each thread walks its stride-TILE slice of root slots.
        for (uint64_t i = t; i < n_slots; i += TILE) {
            const LeafContrib<E>& s = slots[i];
            if (s.count == 0) continue;
            agg_walk_and_copy<E>(s, out_buf + prefix[i]);
        }
        __syncthreads();

        // Phase 2: thread 0 stamps out_buf into a DetAggResult and
        // queues the continuation. No bulk_init / CV directory growth —
        // out_buf IS the result data and outlives the result handle.
        // (out_buf is freed at executor teardown via framework_registry;
        // for the per-test lifecycle Andes runs this is the same
        // window CV's directory backings would have lived in.)
        if (t == 0) {
            void* vec_mem = andes::global_malloc(sizeof(DetAggResult<E>));
            andes_assert(vec_mem != nullptr,
                         "AggregateFinalizeTask: DetAggResult alloc failed\n");
            auto* vec = new (vec_mem) DetAggResult<E>{out_buf, total};
            meta->vector = vec;
            __threadfence();

            andes::global_free(prefix);
            andes::global_free(root);

            auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                make_arg_pack(vec),
                this->reducer_ptr,
                this->future_ptr,
                this->carry_ptr,
                this->parent_reducer_ptr,
                guaranteed_first);
            andes_assert(next_task != nullptr,
                         "AggregateFinalizeTask: failed to allocate EXTRACT_AGGREGATE_RESULT continuation\n");
            next_task->det_view_array     = nullptr;
            next_task->det_view_slot_idx  = 0;
            next_task->det_subtask_count  = 0;
            next_task->det_subtask_chain  = nullptr;
            next_task->det_aggregate_view = nullptr;
            executor->defer(next_task);
        }
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_DET_AGGREGATE_JOIN_CUH
