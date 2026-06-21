/**
 * @file frontier.cuh
 * @brief Double-buffered frontier operation for high-throughput recursive patterns
 *
 * Implements the frontier() flow operator, which bypasses the executor's
 * round-trip overhead by maintaining a double-buffered queue of work items
 * on the GPU. Each round, a typed kernel processes the current buffer while
 * threads write new work items into the next buffer via ctx.spawn() or
 * ctx.reserve()/ctx.write(). A lightweight controller kernel swaps buffers
 * and relaunches via CDP2 cudaStreamTailLaunch.
 *
 * Key features:
 * - Zero per-task allocation (no global_malloc per work item)
 * - No executor round-trip between frontier rounds
 * - Typed kernel — no virtual dispatch
 * - Automatic buffer cleanup when frontier drains
 * - Per-entry continuation into the flow chain for non-killed entries
 *
 * @see wave.cuh for the serial wavefront variant
 */
#ifndef ANDES_FRONTIER_CUH
#define ANDES_FRONTIER_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>

namespace andes {

// Forward declarations
struct ReducerMetadataBase;

/**
 * @brief Control block for double-buffered frontier.
 *
 * Allocated once via Gallatin. Holds two arg buffers, counts, and
 * continuation metadata. Freed automatically when the frontier drains.
 */
template<typename ArgPackType>
struct FrontierControlBlock {
    ArgPackType* buffers[2];
    uint32_t counts[2];
    uint32_t capacity;
    uint32_t active;

    // Continuation metadata
    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;
};

/**
 * @brief Lightweight context for frontier functors.
 *
 * Provides spawn() to write children into the next frontier buffer.
 */
template<uint32_t BlockSize, typename ArgPackType>
struct FrontierContext {
    smem_allocator shared_allocator;
    uint64_t my_tid;
    uint32_t block_id;
    bool filter_passed;

    // Next buffer write target
    ArgPackType* next_buffer;
    uint32_t* next_count;
    uint32_t next_capacity;

    static constexpr uint32_t block_size = BlockSize;

    __device__ uint64_t get_task_id() const { return my_tid; }
    __device__ uint32_t get_block_rank() const { return block_id; }
    __device__ void kill_task() { filter_passed = false; }

    __device__ auto get_block_team() const {
        if constexpr (BlockSize > 1) {
            return cooperative_groups::tiled_partition<BlockSize>(
                cooperative_groups::this_thread_block());
        } else {
            return cooperative_groups::this_thread();
        }
    }

    // Sub-block tile of N threads partitioned off this task's block team.
    template<uint32_t N>
    __device__ auto get_tile_team() const {
        if constexpr (BlockSize > 1) {
            return cooperative_groups::tiled_partition<N>(get_block_team());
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

    /**
     * @brief Reserve N slots in the next frontier. Returns base index.
     */
    __device__ uint32_t reserve(uint32_t n) {
        return atomicAdd(next_count, n);
    }

    /**
     * @brief Write an entry at a previously reserved index.
     */
    template<typename... NewArgs>
    __device__ void write(uint32_t idx, NewArgs... new_args) {
        if (idx < next_capacity) {
            next_buffer[idx] = make_arg_pack(new_args...);
        }
    }

    /**
     * @brief Spawn a single child into the next frontier.
     */
    template<typename... NewArgs>
    __device__ void spawn(NewArgs... new_args) {
        uint32_t base = atomicAdd(next_count, 1);
        if (base < next_capacity) {
            next_buffer[base] = make_arg_pack(new_args...);
        }
    }

    /**
     * @brief Spawn N children into the next frontier with identical args.
     * Each child gets a global tid from its buffer position.
     */
    template<uint32_t M, typename... NewArgs>
    __device__ void spawn(DIMS<M> dims, NewArgs... new_args) {
        uint32_t n = dims.get_size();
        uint32_t base = atomicAdd(next_count, n);
        for (uint32_t i = 0; i < n; i++) {
            if (base + i < next_capacity) {
                next_buffer[base + i] = make_arg_pack(new_args...);
            }
        }
    }
};

// Forward declaration for mutual recursion
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_kernel(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control,
    uint32_t n_entries
);

/**
 * @brief Controller kernel — runs after all frontier work threads complete.
 * Swaps buffers and relaunches, or creates continuation and frees resources.
 */
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_controller(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control
) {
    uint32_t active = control->active;
    uint32_t next_idx = active ^ 1;

    // Reset the buffer we just consumed
    control->counts[active] = 0;

    uint32_t next_n = control->counts[next_idx];
    if (next_n > 0) {
        // Swap and relaunch
        control->active = next_idx;
        uint32_t tpb = ExecBlockSize / BlockSize;
        if (tpb == 0) tpb = 1;
        uint64_t blocks_needed = ((uint64_t)next_n + tpb - 1) / tpb;
        uint32_t n_blocks = (uint32_t)blocks_needed;

        frontier_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                        TaskPathType, ExecutorType, ContinuationIndex,
                        InitialArgsTuple>
            <<<n_blocks, ExecBlockSize, control->smem_bytes,
               cudaStreamTailLaunch>>>(func, control, next_n);
    } else {
        // Frontier drained — per-entry continuations already submitted during execution.
        // Just handle parent reducer decrement and cleanup.
        if (control->parent_reducer_ptr != nullptr) {
            atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                control->parent_reducer_ptr)->pending_defers, 1);
        }

        // Free buffers and control block
        andes::global_free(control->buffers[0]);
        andes::global_free(control->buffers[1]);
        andes::global_free(control);
    }
}

/**
 * @brief Double-buffered frontier kernel.
 * Runs functor for each entry in current buffer. Threads spawn children
 * into the next buffer via ctx.spawn(). Tail-launches controller.
 */
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_kernel(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control,
    uint32_t n_entries
) {
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    uint32_t active = control->active;
    ArgPackType* current = control->buffers[active];
    ArgPackType* next = control->buffers[active ^ 1];
    uint32_t* next_count = &control->counts[active ^ 1];

    constexpr uint32_t bs = BlockSize;

    FrontierContext<BlockSize, ArgPackType> ctx{
        allocator, 0, 0, true,
        next, next_count, control->capacity
    };

    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if constexpr (bs == 1) {
        if (global_tid < n_entries) {
            ctx.my_tid = global_tid;
            auto result = current[global_tid].apply_with_context(func, ctx);

            // If not killed, create continuation task for next flow stage
            if constexpr (ContinuationIndex < TaskPathType::task_count) {
                if (ctx.filter_passed) {
                    auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                    auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                    auto result_pack = make_arg_pack(result);
                    auto* next_task = tp->template createNextTask<
                        ContinuationIndex, InitialArgsTuple>(
                        result_pack,
                        reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                        control->future_ptr,
                        control->carry_ptr,
                        reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr),
                        false);
                    if (next_task != nullptr) {
                        exec->submit(next_task, 0);
                    }
                }
            }
        }
    } else {
        uint32_t tasks_per_block = blockDim.x / bs;
        uint32_t local_task = threadIdx.x / bs;
        uint32_t block_rank = threadIdx.x % bs;
        ctx.block_id = block_rank;

        for (uint64_t base = blockIdx.x * tasks_per_block;
             base < n_entries;
             base += gridDim.x * tasks_per_block) {

            uint64_t lt = base + local_task;
            if (lt < n_entries && local_task < tasks_per_block) {
                ctx.my_tid = lt;
                ctx.filter_passed = true;
                auto result = current[lt].apply_with_context(func, ctx);

                // Only block_rank 0 creates continuation
                if constexpr (ContinuationIndex < TaskPathType::task_count) {
                    if (ctx.filter_passed && block_rank == 0) {
                        auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                        auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                        auto result_pack = make_arg_pack(result);
                        auto* next_task = tp->template createNextTask<
                            ContinuationIndex, InitialArgsTuple>(
                            result_pack,
                            reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                            control->future_ptr,
                            control->carry_ptr,
                            reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr),
                            false);
                        if (next_task != nullptr) {
                            exec->submit(next_task, 0);
                        }
                    }
                }
            }

            __syncthreads();
            if (threadIdx.x == 0) allocator.reset();
            __syncthreads();
        }
    }

    // Tail-launch controller after ALL blocks complete
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        frontier_controller<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                            TaskPathType, ExecutorType, ContinuationIndex,
                            InitialArgsTuple>
            <<<1, 1, 0, cudaStreamTailLaunch>>>(func, control);
    }
}

// ---------------------------------------------------------------------------
// INLINE frontier driver for backends that cannot host CDP child kernels (the
// persistent-megakernel WorkStealingExecutor). Runs the entire double-buffered
// BFS inside the calling task's run() on a single thread (tid==0/block_id==0):
// process current buffer entry-by-entry (functor may spawn into the next buffer
// and surviving entries submit per-entry continuations through executor->submit),
// swap buffers, repeat until the frontier drains, then decrement the parent
// reducer. No detached kernels, so the WS scheduler tracks the spawned
// continuations and the inherited future resolves.
//
// PHASE C: single-thread processing of each frontier level (correct for any
// frontier width; a grid-wide level pass is a later optimization). BlockSize>1
// cooperative tiles inside the functor are not used by the inline path.
template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename CapacityFunctor, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void ws_inline_frontier(
    Lambda func,
    CapacityFunctor capacity_func,
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    smem_allocator pass_alloc)
{
    using AP = ArgPack<Args...>;

    uint32_t capacity = initial_args.apply(capacity_func);

    AP* buffers[2];
    buffers[0] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    buffers[1] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    // FrontierContext::spawn/reserve do atomicAdd on next_count — that requires a
    // GLOBAL address (atom on a stack-local pointer traps in Release). Back the
    // counter with a Gallatin uint32_t even though this driver is single-threaded.
    uint32_t* next_count = (uint32_t*)andes::global_malloc(sizeof(uint32_t));

    uint32_t active = 0;
    uint32_t cur_count = 1;
    buffers[0][0] = initial_args;

    FrontierContext<BlockSize, AP> ctx{
        pass_alloc, 0, 0, true,
        nullptr, nullptr, capacity
    };

    while (cur_count > 0) {
        AP* current = buffers[active];
        uint32_t next_idx = active ^ 1;
        AP* next = buffers[next_idx];
        *next_count = 0;

        ctx.next_buffer = next;
        ctx.next_count = next_count;

        for (uint32_t i = 0; i < cur_count; ++i) {
            ctx.my_tid = i;
            ctx.filter_passed = true;
            auto result = current[i].apply_with_context(func, ctx);
            if (!pass_alloc.is_null()) pass_alloc.reset();

            if constexpr (ContinuationIndex < TaskPathType::task_count) {
                if (ctx.filter_passed) {
                    auto result_pack = make_arg_pack(result);
                    auto* next_task = task_path->template createNextTask<
                        ContinuationIndex, InitialArgsTuple>(
                        result_pack, reducer_ptr, future_ptr, carry_ptr,
                        parent_reducer_ptr, false);
                    if (next_task != nullptr) executor->submit(next_task, 0);
                }
            }
        }

        active = next_idx;
        cur_count = *next_count;
    }

    __threadfence();
    andes::global_free(buffers[0]);
    andes::global_free(buffers[1]);
    andes::global_free(next_count);

    if (parent_reducer_ptr != nullptr) {
        atomicSub(&parent_reducer_ptr->pending_defers, 1);
    }
}

/**
 * @brief Launch a frontier chain from device code (called from execute_chain).
 *
 * Allocates control block + double buffers via Gallatin, seeds initial
 * frontier, and fire-and-forget launches the first frontier kernel.
 */
template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename CapacityFunctor, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_frontier(
    Lambda func,
    CapacityFunctor capacity_func,
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes
) {
    using AP = ArgPack<Args...>;
    using FCB = FrontierControlBlock<AP>;

    // Call capacity functor to determine buffer size
    uint32_t capacity = initial_args.apply(capacity_func);

    // Allocate control block and buffers
    auto* control = (FCB*)andes::global_malloc(sizeof(FCB));
    control->buffers[0] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    control->buffers[1] = (AP*)andes::global_malloc(capacity * sizeof(AP));
    control->counts[0] = 1;
    control->counts[1] = 0;
    control->capacity = capacity;
    control->active = 0;
    control->task_path = task_path;
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();

    // Seed: single entry with initial args
    control->buffers[0][0] = initial_args;

    __threadfence();

    constexpr uint32_t ebs = ExecutorType::ExecutorBlockSize;
    uint32_t tpb = ebs / BlockSize;
    if (tpb == 0) tpb = 1;
    uint32_t n_blocks = 1;

    frontier_kernel<Lambda, BlockSize, AP, ebs,
                    TaskPathType, ExecutorType,
                    ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
            func, control, 1);
}

} // namespace andes

#endif // ANDES_FRONTIER_CUH
