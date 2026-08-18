// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file agg_phase1_join.cuh
 * @brief Lock-free finalize for Phase 1 stride-1 flat
 *        `for_each(N).deterministic_aggregate(scalar)`.
 *
 * Conceptually this is the **degenerate single-node case of the parallel
 * aggregate tree**. A flat for_each spawn = a tree of depth 1 with one
 * node and N leaf slots; multi-level nested for_each = deeper tree.
 *
 * For any aggregate where the tree shape is known at spawn time (i.e.
 * no RECURSE in the segment — only FOR_EACH levels with statically- or
 * dynamically-determined fanouts), the framework knows up-front:
 *   - how many slots each node holds,
 *   - which round the leaves of each subtree finish (round R+L for level L),
 *   - and therefore which round the level's materialize should run in.
 *
 * That means we don't need atomic-based "last decrementer fires the
 * cascade" detection — the executor's natural round ordering (via
 * `cudaStreamTailLaunch`) is already the per-level barrier.
 *
 * This file currently implements just the depth-1 case (single FOR_EACH
 * + scalar det_aggregate). Extending it to multi-level nested for_each
 * without recurse is the natural next step: at each for_each spawn site,
 * pre-queue the materialize task for the round just after that level's
 * leaves complete. Recurse stays on the existing Phase 3 atomic cascade
 * because recurse is the one operator whose child count is genuinely
 * dynamic.
 *
 * ── Why this is fast ─────────────────────────────────────────────────
 *
 * The previous depth-1 design used a per-leaf `atomicSub(&view->pending, 1u)`
 * so the last decrementer could fire the finalize. At 1 B leaves that's
 * ≥ 32 M warp-coalesced atomics on a single cacheline, dominating the
 * flat-billion test at ~15 s.
 *
 * Lock-free design: at FOR_EACH spawn time (round R), we
 *   - allocate the view (existing),
 *   - defer the leaf task (existing — runs at round R+1),
 *   - `submit(finalize, R + 2)` for the new finalize task (runs at R+2).
 *
 * The leaf handler is then just: write `view->slots()[task_id] = value`.
 * No atomic, no last-detector branch. The kernel-end barrier across
 * rounds is the synchronisation primitive.
 *
 * ── Safety gates ────────────────────────────────────────────────────
 *
 * The lock-free path applies ONLY when `!agg_needs_subtree && !det_agg_is_vec`:
 *   - `agg_needs_subtree == false` ⇒ no RECURSE and no nested FOR_EACH
 *     in the segment. Those keep the atomic-based Phase 3 cascade.
 *   - `det_agg_is_vec == false` ⇒ scalar return (Phase 1 zero-copy).
 *     Phase 2 vec still pre-aggregates via scan+tile and uses an atomic
 *     trigger today; can be moved to the same round-based scheme later.
 */

#ifndef ANDES_AGG_PHASE1_JOIN_CUH
#define ANDES_AGG_PHASE1_JOIN_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/det_aggregate_view.cuh>
#include <andes/operations/reduce.cuh>          // DeterministicAggregateMetadata
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/det_agg_result.cuh>
#include <cstdint>

namespace andes {

template<typename E,
         typename TaskPathType,
         size_t ContinuationIndex,
         typename InitialArgsTuple,
         typename CurrentArgsPack,
         typename ExecutorType>
struct Phase1FlatFinalizeTask : GpuTaskBase {
    using ViewT             = DetAggregateView<E>;
    using MetaT             = DeterministicAggregateMetadata<E>;
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    ViewT*              view;
    MetaT*              meta;
    uint64_t            n;          // slot count, known at FOR_EACH spawn
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ Phase1FlatFinalizeTask(
        ViewT* v, MetaT* m, uint64_t n_slots,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(/*n_threads*/ 1u, /*block_size*/ 1u),
          view(v), meta(m), n(n_slots),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &Phase1FlatFinalizeTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<Phase1FlatFinalizeTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t /*logical_tid*/, uint32_t /*block_id*/) override {
        // Zero-copy result: view->slots() is already a contiguous E[N].
        // The view stays alive as backing storage for one more round so
        // the user's continuation transform (which runs in round R+1)
        // can read it. The defer_free below schedules the reclaim for
        // end of R+1.
        E* result_buf = (n > 0) ? reinterpret_cast<E*>(view->slots()) : nullptr;

        void* rm = andes::global_malloc(sizeof(DetAggResult<E>));
        andes_assert(rm != nullptr,
                     "Phase1FlatFinalizeTask: DetAggResult alloc failed\n");
        auto* vec = new (rm) DetAggResult<E>{result_buf, n};
        meta->vector = vec;
        __threadfence();

        auto* next_task = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
            make_arg_pack(vec),
            this->reducer_ptr,
            this->future_ptr,
            this->carry_ptr,
            this->parent_reducer_ptr,
            guaranteed_first);
        andes_assert(next_task != nullptr,
                     "Phase1FlatFinalizeTask: continuation alloc failed\n");
        next_task->det_view_array     = nullptr;
        next_task->det_view_slot_idx  = 0;
        next_task->det_subtask_count  = 0;
        next_task->det_subtask_chain  = nullptr;
        next_task->det_aggregate_view = nullptr;
        executor->defer(next_task);

        // We ran in round R. next_task (the user's continuation) runs in
        // R+1 and reads vec->data (= view->slots()). Both `view` and
        // `vec` are safe to release at end of R+1: the continuation has
        // returned, no other downstream op references them. Counter=1
        // → drain in round R puts them in passive with counter=0; round
        // R+1 swaps them into active; end of R+1 drains and frees.
        if (view != nullptr) executor->defer_free(static_cast<void*>(view), 1u);
        executor->defer_free(static_cast<void*>(vec), 1u);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_AGG_PHASE1_JOIN_CUH
