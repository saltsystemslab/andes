#ifndef ANDES_RECURSE_TASK_CUH
#define ANDES_RECURSE_TASK_CUH

#include <andes/core/task_base.cuh>
#include <andes/core/reducer_base.cuh>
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
    static constexpr uint32_t tile_size = 1;

    CleanTaskPathType* task_path_ptr;
    ExecutorType* executor;
    Lambda func;
    ArgPack<Args...> args;
    DIMS<N_DIMS> dims;
    void* metadata_slots[1];

    __device__ RecurseTask(CleanTaskPathType* tp, ExecutorType* exec, Lambda f, ArgPack<Args...> a, DIMS<N_DIMS> d)
        : GpuTaskBase(d.get_size(), BlockSize, 1), task_path_ptr(tp), executor(exec), func(f), args(a), dims(d) {
        metadata_slots[0] = nullptr;
    }

    __device__ bool run(smem_allocator allocator, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (tid >= dims.get_size()) return true;

        auto ctx = task_path_ptr->make_context(this, allocator, round, tid, block_id);
        ctx.in_recurse = true;

        auto result = args.apply_with_context(func, ctx);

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

    __device__ GpuTaskBase* copy_to_device() override {
        void* mem = andes::global_malloc(sizeof(RecurseTask));
        if (mem == nullptr) return nullptr;
        memcpy(mem, this, sizeof(RecurseTask));
        andes::global_free_host(this);
        return static_cast<GpuTaskBase*>(mem);
    }

    __device__ bool ready() const override {
        if (this->reducer_ptr != nullptr) {
            if (this->reducer_ptr->pending_defers != 0) return false;
        }
        return true;
    }

    __device__ void set_metadata_slot(size_t, void*) override {}
    __device__ void* get_metadata_slot(size_t) const override { return nullptr; }
};

} // namespace andes

#endif // ANDES_RECURSE_TASK_CUH
