// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_RECURSE_TASK_CUH
#define ANDES_RECURSE_TASK_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/core/det_reduce_view.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/dims.cuh>

namespace andes {

/**
 * @brief Task for recursive subtask spawning with continuation support
 *
 * RecurseTask runs a functor across dims.get_size() threads, then each thread
 * creates the next task in the flow chain (at ContinuationIndex). The child
 * "thinks it is task N" and enqueues task N+1 on completion, inheriting
 * reducer/future/carry from its parent.
 *
 * Uses TaskPathContext as its execution context, so recurse functors get the
 * same ctx interface as regular flow operations (get_coords, get_task_id, etc).
 */
template<typename TaskPathType, size_t ContinuationIndex, typename InitialArgsTuple,
         typename ExecutorType, uint32_t N_DIMS, uint32_t BlockSize, typename Lambda, typename... Args>
struct RecurseTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    // Type aliases for TaskPathContext compatibility
    using task_path_type = TaskPathType;
    using initial_args_tuple = InitialArgsTuple;
    static constexpr size_t task_index = ContinuationIndex - 1;
    static constexpr uint32_t block_size = BlockSize;

    CleanTaskPathType* task_path_ptr;
    ExecutorType* executor;
    Lambda func;
    ArgPack<Args...> args;
    DIMS<N_DIMS> dims;
    // Lever B coarsening SATURATION width, propagated from the spawning
    // context. 0 = coarsening disabled.
    uint32_t saturate = 0;

    __device__ RecurseTask(CleanTaskPathType* tp, ExecutorType* exec, Lambda f, ArgPack<Args...> a, DIMS<N_DIMS> d)
        : GpuTaskBase(d.get_size(), BlockSize), task_path_ptr(tp), executor(exec), func(f), args(a), dims(d) {
        run_direct = &RecurseTask::run_trampoline;
    }

    __device__ static bool run_trampoline(GpuTaskBase* base, smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id) {
        // Virtual call through the base (as before: run() is virtual). Naming
        // the concrete run() here would force its instantiation inside the
        // previous stage's, nesting every stage of a Flows chain (O(chain length)
        // template depth); through the base it is instantiated via the vtable.
        return base->run(allocator, round, tid, block_id);
    }

    __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (tid >= dims.get_size()) return true;

        // Build a recurse-flavoured context so the body of `func` can
        // call `ctx.subtask(...)`. Outside recurse the bare
        // TaskPathContext doesn't expose subtask, so user code that
        // misplaces a subtask call fails to compile.
        auto ctx = task_path_ptr->make_recurse_context(this, &func, allocator, round, tid, block_id);
        // Recurse bodies start with fresh subtask state: per-tid count is 0;
        // chain is lazily allocated by the first ctx.subtask call. The
        // det_subtask_count/chain values copied by make_context (from the
        // parent task) describe the PARENT's chain, not this body's.
        ctx.det_subtask_count = 0;
        ctx.det_subtask_chain = nullptr;
        // Lever B: seed the saturation width (propagated from the parent) and,
        // when coarsening is enabled, read the live recurse frontier once (the #
        // of concurrent recursive tasks this round — the parallelism already
        // available). Exposed for BOTH the automatic recurse->reduce fold AND a
        // manual functor (no reduce, e.g. karatsuba) that reads ctx.recurse_
        // frontier to decide when to run its subtree locally.
        ctx.recurse_saturate = saturate;
        if (saturate == 0xFFFFFFFFu)  ctx.auto_saturated   = (executor->auto_saturated != 0);  // .saturate() auto knee
        else if (saturate != 0)       ctx.recurse_frontier = executor->get_n_live_tasks(round, 0);  // manual W
        using _RRI_run = typename std::decay_t<decltype(ctx)>::_RRI;
        if constexpr (_RRI_run::has_reduce) {
            bool _may_fold = (saturate == 0xFFFFFFFFu) ? ctx.auto_saturated : (saturate != 0);
            if (_may_fold)
                ctx._fold_acc = andes::fold_identity<typename _RRI_run::R, typename _RRI_run::E>();
        }

        auto result = args.apply_with_context(func, ctx);

        // A node that folded its children carries their combined subtree value:
        // fold it into the node's contribution and FORCE the continuation
        // (override the user's kill_task) so it reaches the reducer. Spawned
        // nodes are untouched — their children contribute independently.
        if constexpr (_RRI_run::has_reduce) {
            if (ctx._did_fold) {
                result = ctx.filter_passed   // a killed node contributes only its folded children
                       ? andes::fold_into_result<typename _RRI_run::R>(result, ctx._fold_acc)
                       : andes::fold_acc_as_result<typename _RRI_run::R>(result, ctx._fold_acc);
                ctx.filter_passed = true;
            }
        }

        if (ctx.filter_passed) {
            if constexpr (ContinuationIndex < CleanTaskPathType::task_count) {
                auto result_pack = make_arg_pack(result);
                auto* next = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                    result_pack,
                    this->reducer_ptr,
                    this->future_ptr,
                    this->carry_ptr,
                    this->parent_reducer_ptr,
                    false
                );
                if (next != nullptr) {
                    // Propagate hyperreducer state to the continuation. The
                    // RecurseTask's det_view_array / det_aggregate_view is
                    // the shared view for all its tids; each tid's body slot
                    // lives at (det_view_slot_idx + tid * SLOTS_PER_CHILD),
                    // with subtree slots immediately after. det_subtask_count
                    // is per-tid — copy from ctx, not from this->det_subtask_count.
                    // At most one of det_view_array / det_aggregate_view is
                    // non-null in any given flow (the FOR_EACH spawn site's
                    // static_assert enforces this), so both can be propagated
                    // safely.
                    next->det_view_array      = this->det_view_array;
                    next->det_aggregate_view  = this->det_aggregate_view;
                    next->det_view_slot_idx   = this->det_view_slot_idx + tid * SLOTS_PER_CHILD;
                    next->det_subtask_count   = ctx.det_subtask_count;
                    next->det_subtask_chain   = ctx.det_subtask_chain;
                    executor->submit(next, round);
                }
            }
        }

        return ctx.filter_passed;
    }

    __device__ uint64_t get_total_threads() const override {
        return dims.get_size() * BlockSize;
    }

    __device__ uint64_t map_to_logical_tid(uint64_t internal_tid) const override {
        if constexpr (BlockSize == 1) {
            return internal_tid;
        } else {
            return internal_tid / BlockSize;
        }
    }

    __device__ uint64_t map_to_block_id(uint64_t internal_tid) const override {
        if constexpr (BlockSize == 1) {
            return 0;
        } else {
            return internal_tid % BlockSize;
        }
    }

    __device__ void destroy() override {}

    __device__ bool ready() const override {
        if (this->reducer_ptr != nullptr) {
            if (this->reducer_ptr->pending_defers != 0) return false;
        }
        return true;
    }

};

} // namespace andes

#endif // ANDES_RECURSE_TASK_CUH
