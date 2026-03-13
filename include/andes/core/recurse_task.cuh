#ifndef ANDES_RECURSE_TASK_CUH
#define ANDES_RECURSE_TASK_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>

namespace andes {

// Forward declaration
template<typename TaskPathType, size_t ContinuationIndex, typename InitialArgsTuple, typename ExecutorType>
struct RecurseContext;

/**
 * @brief Task for recursive subtask spawning with continuation support
 *
 * RecurseTask runs a single functor, then creates the next task in the flow
 * chain (at ContinuationIndex). The child "thinks it is task N" and enqueues
 * task N+1 on completion, inheriting reducer/future/carry from its parent.
 */
template<typename TaskPathType, size_t ContinuationIndex, typename InitialArgsTuple,
         typename ExecutorType, typename Lambda, typename... Args>
struct RecurseTask : GpuTaskBase {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    CleanTaskPathType* task_path_ptr;
    ExecutorType* executor;
    Lambda func;
    ArgPack<Args...> args;

    __device__ RecurseTask(CleanTaskPathType* tp, ExecutorType* exec, Lambda f, ArgPack<Args...> a)
        : GpuTaskBase(1, 1, 1), task_path_ptr(tp), executor(exec), func(f), args(a) {}

    __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        RecurseContext<TaskPathType, ContinuationIndex, InitialArgsTuple, ExecutorType> ctx;
        ctx.task_path_ptr = task_path_ptr;
        ctx.executor = executor;
        ctx.reducer_ptr = this->reducer_ptr;
        ctx.parent_reducer_ptr = this->parent_reducer_ptr;
        ctx.future_ptr = this->future_ptr;
        ctx.carry_ptr = this->carry_ptr;
        ctx.round = round;
        ctx.filter_passed = true;

        auto result = args.apply_with_context(func, ctx);

        // Create continuation task at the next group in the chain
        // The continuation inherits parent_reducer_ptr and will decrement
        // pending_defers when it completes (at the last group)
        if constexpr (ContinuationIndex < CleanTaskPathType::task_count) {
            auto result_pack = make_arg_pack(result);
            auto* next = task_path_ptr->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                result_pack,
                this->reducer_ptr,
                this->future_ptr,
                this->carry_ptr,
                this->parent_reducer_ptr,
                false  // subtask continuation is never is_first
            );
            if (next != nullptr) {
                executor->submit(next, round);
            }
        }

        return ctx.filter_passed;
    }

    __device__ void destroy() override {}

    __device__ bool ready() const override {
        if (this->reducer_ptr != nullptr) {
            if (this->reducer_ptr->pending_defers != 0) return false;
        }
        return true;
    }

    __device__ void set_metadata_slot(size_t, void*) override {}
    __device__ void* get_metadata_slot(size_t) const override { return nullptr; }
};

/**
 * @brief Context provided to recurse functors inside RecurseTask
 *
 * Supports subtask(lambda, args...) for spawning child RecurseTasks
 * and kill_task() to prevent continuation creation.
 */
template<typename TaskPathType, size_t ContinuationIndex, typename InitialArgsTuple, typename ExecutorType>
struct RecurseContext {
    using CleanTaskPathType = std::remove_reference_t<TaskPathType>;

    CleanTaskPathType* task_path_ptr;
    ExecutorType* executor;
    ReducerMetadataBase* reducer_ptr;
    ReducerMetadataBase* parent_reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    uint32_t round;
    bool filter_passed;

    template<typename F, typename... SubArgs>
    __device__ void subtask(F func, SubArgs... sub_args) {
        auto arg_pack = make_arg_pack(sub_args...);
        using TaskType = RecurseTask<TaskPathType, ContinuationIndex, InitialArgsTuple,
                                     ExecutorType, F, SubArgs...>;

        void* mem = global_malloc(sizeof(TaskType));
        andes_assert(mem != nullptr, "Failed to allocate RecurseTask\n");

        auto* new_task = new (mem) TaskType(task_path_ptr, executor, func, arg_pack);
        new_task->reducer_ptr = reducer_ptr;
        new_task->parent_reducer_ptr = reducer_ptr;  // subtask tracks against our reducer
        new_task->future_ptr = future_ptr;
        new_task->carry_ptr = carry_ptr;

        __threadfence_system();
        executor->submit(new_task, round);
    }

    __device__ void kill_task() {
        filter_passed = false;
    }
};

} // namespace andes

#endif // ANDES_RECURSE_TASK_CUH
