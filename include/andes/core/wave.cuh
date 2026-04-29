/**
 * @file wave.cuh
 * @brief Self-relaunching wavefront operation for serial dependency chains
 *
 * Implements the wave() flow operator for patterns where each round of work
 * spawns exactly one next round (wavefront/anti-diagonal patterns). The kernel
 * tail-launches itself via CDP2 cudaStreamTailLaunch, eliminating executor
 * round-trip overhead. A single WaveControlBlock is reused across all waves.
 *
 * Ideal for: Smith-Waterman, wavefront DP, iterative solvers with fixed structure.
 *
 * @see frontier.cuh for the fan-out variant with double-buffered queues
 */
#ifndef ANDES_WAVE_CUH
#define ANDES_WAVE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cooperative_groups.h>

namespace andes {

// Forward declaration
struct ReducerMetadataBase;

/**
 * @brief Control block for wave self-relaunch.
 *
 * Allocated once, reused across all waves. One thread per wave writes
 * the next wave's dimensions and args; the kernel tail-launches itself.
 * When the chain terminates, the continuation task is created and submitted.
 */
template<typename ArgPackType>
struct WaveControlBlock {
    ArgPackType args;
    uint32_t n_threads;
    bool has_next;

    // Continuation metadata — inherited from the parent FlowTask
    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;

    __device__ void reset() { has_next = false; }
};

/**
 * @brief Lightweight context for wave functors.
 */
template<uint32_t BlockSize, typename ArgPackType>
struct WaveContext {
    smem_allocator shared_allocator;
    uint64_t my_tid;
    uint32_t block_id;
    bool filter_passed;
    WaveControlBlock<ArgPackType>* control;

    static constexpr uint32_t block_size = BlockSize;
    static constexpr uint32_t tile_size = 1;

    __device__ uint64_t get_task_id() const { return my_tid; }
    __device__ uint32_t get_block_rank() const { return block_id; }
    __device__ uint32_t get_tile_rank() const { return 0; }
    __device__ void kill_task() { filter_passed = false; }

    __device__ auto get_block_team() const {
        if constexpr (BlockSize > 1) {
            return cooperative_groups::tiled_partition<BlockSize>(
                cooperative_groups::this_thread_block());
        } else {
            return cooperative_groups::this_thread();
        }
    }

    __device__ void* allocate(uint32_t n_bytes) {
        return shared_allocator.allocate(n_bytes);
    }

    template<typename Group>
    __device__ void* allocate(uint32_t n_bytes, Group& team) {
        void* ptr = nullptr;
        if (team.thread_rank() == 0) {
            ptr = shared_allocator.allocate(n_bytes);
        }
        ptr = team.shfl(ptr, 0);
        return ptr;
    }

    template<uint32_t M, typename... NewArgs>
    __device__ void next_wave(DIMS<M> dims, NewArgs... new_args) {
        control->args = make_arg_pack(new_args...);
        control->n_threads = dims.get_size();
        control->has_next = true;
    }
};

/**
 * @brief Self-relaunching wave kernel.
 *
 * On termination (no next_wave), creates the continuation task at
 * ContinuationIndex and submits it to the executor.
 *
 * @tparam Lambda         Functor type
 * @tparam BlockSize      Cooperative block size
 * @tparam ArgPackType    ArgPack type for functor args
 * @tparam ExecBlockSize  Executor's block size for kernel launches
 * @tparam TaskPathType   TaskPath type for continuation creation
 * @tparam ExecutorType   Executor type
 * @tparam ContinuationIndex  Index of next fused group in the flow
 * @tparam InitialArgsTuple   Initial args tuple for type deduction
 */
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_kernel(
    Lambda func,
    WaveControlBlock<ArgPackType>* control,
    uint32_t n_logical_tasks
) {
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        control->reset();
    }
    __threadfence();

    constexpr uint32_t bs = BlockSize;
    uint32_t tasks_per_block = blockDim.x / bs;
    uint32_t local_task = threadIdx.x / bs;
    uint32_t block_rank = threadIdx.x % bs;

    WaveContext<BlockSize, ArgPackType> ctx{
        allocator, 0, block_rank, true, control
    };

    for (uint64_t base = blockIdx.x * tasks_per_block;
         base < n_logical_tasks;
         base += gridDim.x * tasks_per_block) {

        uint64_t lt = base + local_task;
        if (lt < n_logical_tasks && local_task < tasks_per_block) {
            ctx.my_tid = lt;
            ctx.filter_passed = true;
            control->args.apply_with_context(func, ctx);
        }

        __syncthreads();
        if (threadIdx.x == 0) allocator.reset();
        __syncthreads();
    }

    __threadfence();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (control->has_next) {
            // Tail-launch next wave
            uint32_t next_n = control->n_threads;
            uint32_t tpb = ExecBlockSize / bs;
            if (tpb == 0) tpb = 1;
            uint64_t blocks_needed = ((uint64_t)next_n + tpb - 1) / tpb;
            uint32_t n_blocks = blocks_needed < control->max_blocks
                ? (uint32_t)blocks_needed : control->max_blocks;

            wave_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                        TaskPathType, ExecutorType, ContinuationIndex,
                        InitialArgsTuple>
                <<<n_blocks, ExecBlockSize, control->smem_bytes,
                   cudaStreamTailLaunch>>>(func, control, next_n);
        } else {
            // Wave chain done — create continuation if one exists
            auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
            auto* exec = reinterpret_cast<ExecutorType*>(control->executor);

            if constexpr (ContinuationIndex < TaskPathType::task_count) {
                auto* next = tp->template createNextTask<
                    ContinuationIndex, InitialArgsTuple>(
                    control->args,
                    reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                    control->future_ptr,
                    control->carry_ptr,
                    reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr),
                    true);
                if (next != nullptr) {
                    exec->submit(next, 0);
                }
            } else {
                // No continuation — decrement parent reducer if present
                if (control->parent_reducer_ptr != nullptr) {
                    atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                        control->parent_reducer_ptr)->pending_defers, 1);
                }
            }

            // Free the control block
            andes::global_free(control);
        }
    }
}

/**
 * @brief Launch a wave chain from device code (called from FlowTask execute_chain).
 */
template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_wave(
    Lambda func,
    TaskPathType* task_path,
    ExecutorType* executor,
    uint32_t n_threads,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes
) {
    using AP = ArgPack<Args...>;
    using WCB = WaveControlBlock<AP>;

    void* mem = andes::global_malloc(sizeof(WCB));
    auto* control = new (mem) WCB();
    control->args = initial_args;
    control->n_threads = n_threads;
    control->has_next = false;
    control->task_path = task_path;
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();

    constexpr uint32_t bs = BlockSize;
    constexpr uint32_t ebs = ExecutorType::ExecutorBlockSize;
    uint32_t tpb = ebs / bs;
    if (tpb == 0) tpb = 1;
    uint64_t blocks_needed = ((uint64_t)n_threads + tpb - 1) / tpb;
    uint32_t n_blocks = blocks_needed < control->max_blocks
        ? (uint32_t)blocks_needed : control->max_blocks;

    wave_kernel<Lambda, BlockSize, AP, ebs,
                TaskPathType, ExecutorType,
                ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
            func, control, n_threads);
}

} // namespace andes

#endif // ANDES_WAVE_CUH
