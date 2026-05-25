/**
 * @file agg_tree_finalize.cuh
 * @brief Finalize task for the AggTreeNode<E, D> fused-dispatch path.
 *
 * Mirrors Phase1FlatFinalizeTask's role in the existing flat-billion
 * pattern, but pointed at an AggTreeNode<E, D>::data buffer instead of
 * a DetAggregateView<E>::slots() region. Wraps the flat result buffer
 * in a DetAggResult and defers the user's continuation transform.
 *
 * Scheduling:
 *   The DET_AGGREGATE leaf handler, after the last leaf writes to
 *   tree->data, has tid==0 allocate one of these tasks and `defer()`
 *   it onto the holder queue. The executor's round transition
 *   (cudaStreamTailLaunch) gives us the kernel-end barrier we need
 *   so every leaf write is visible by the time finalize runs.
 *
 * Lifetime:
 *   tree, tree->data, and the DetAggResult are released via
 *   `executor->defer_free(ptr, 1)` (rounds_remaining=1) so the
 *   continuation transform (which reads them in R+1) sees valid
 *   memory; the drain at end of R+1 reclaims them.
 */

#ifndef ANDES_AGG_TREE_FINALIZE_CUH
#define ANDES_AGG_TREE_FINALIZE_CUH

#include <andes/core/agg_tree_node.cuh>
#include <andes/core/task_base.cuh>
#include <andes/operations/reduce.cuh>          // DeterministicAggregateMetadata
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/det_agg_result.cuh>
#include <cstdint>

namespace andes {

template<typename E,
         uint32_t  D,
         typename  TaskPathType,
         size_t    ContinuationIndex,
         typename  InitialArgsTuple,
         typename  CurrentArgsPack,
         typename  ExecutorType>
struct AggTreeFinalizeTask : GpuTaskBase {
    using TreeT             = AggTreeNode<E, D>;
    using MetaT             = DeterministicAggregateMetadata<E>;
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    TreeT*              tree;
    MetaT*              meta;
    uint64_t            n;            // tree->total_size, snapshotted at allocation
    CleanTaskPathType*  task_path_ptr;
    ExecutorType*       executor;
    CurrentArgsPack     init_args;
    bool                guaranteed_first;

    __device__ AggTreeFinalizeTask(
        TreeT* t, MetaT* m, uint64_t n_slots,
        CleanTaskPathType* tp, ExecutorType* exec,
        CurrentArgsPack args, bool gf)
        : GpuTaskBase(/*n_threads*/ 1u, /*block_size*/ 1u),
          tree(t), meta(m), n(n_slots),
          task_path_ptr(tp), executor(exec),
          init_args(args), guaranteed_first(gf)
    {
        run_direct = &AggTreeFinalizeTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator,
                                          uint32_t round, uint64_t tid, uint32_t block_id) {
        return static_cast<AggTreeFinalizeTask*>(base)->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator /*alloc*/, uint32_t /*round*/,
                        uint64_t /*logical_tid*/, uint32_t /*block_id*/) override {
        // Zero-copy result: AggTreeNode<E, D>::data is already a
        // contiguous E[N] buffer in deterministic leaf order. Wrap it
        // and hand to the continuation.
        E* result_buf = (n > 0) ? tree->data : nullptr;

        void* rm = andes::global_malloc(sizeof(DetAggResult<E>));
        andes_assert(rm != nullptr,
                     "AggTreeFinalizeTask: DetAggResult alloc failed\n");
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
                     "AggTreeFinalizeTask: continuation alloc failed\n");
        next_task->det_view_array     = nullptr;
        next_task->det_view_slot_idx  = 0;
        next_task->det_subtask_count  = 0;
        next_task->det_subtask_chain  = nullptr;
        next_task->det_aggregate_view = nullptr;
        executor->defer(next_task);

        // Release tree descriptor, its flat data buffer, and the
        // DetAggResult — all read by the continuation in round R+1.
        // counter=1 lets the drain reclaim them at end of R+1 (see
        // defer-free-multi-round memory).
        if (tree->data != nullptr) {
            executor->defer_free(static_cast<void*>(tree->data), 1u);
        }
        executor->defer_free(static_cast<void*>(tree), 1u);
        executor->defer_free(static_cast<void*>(vec), 1u);
        return true;
    }

    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
};

}  // namespace andes

#endif  // ANDES_AGG_TREE_FINALIZE_CUH
