// SPDX-License-Identifier: BSD-3-Clause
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

#include <andes/utils/flow_profile.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/warp_atomic.cuh>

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
    // Undersaturation coarsening width, threaded from frontier_holder::saturate.
    // 0 = off; 0xFFFFFFFF = auto (round width < one GPU wave); else a manual W.
    uint32_t saturate;
    // ~one GPU wave of TASKS = num_sms × (ExecBlockSize/BlockSize). Computed once
    // at launch; the auto (.saturate()) threshold. NOTE: NOT max_blocks (which is
    // num_sms × oversubscription cap) — this is num_sms × tasks/block, matching
    // the recurse frontier gate.
    uint32_t wave;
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

    // Undersaturation coarsening signal (seeded per round by frontier_kernel).
    // frontier_width = this round's entry count; wave = ~one GPU wave of tasks;
    // saturate = the .saturate<W>() config (0 off, 0xFFFFFFFF auto).
    uint32_t frontier_width = 0;
    uint32_t wave = 0;
    uint32_t saturate = 0;

    static constexpr uint32_t block_size = BlockSize;

    __device__ uint64_t get_task_id() const { return my_tid; }
    __device__ uint32_t get_block_rank() const { return block_id; }
    __device__ void kill_task() { filter_passed = false; }

    // True when this round is too THIN to justify a round-trip, so the functor
    // should expand this entry's descendants LOCALLY (a serial mini-frontier)
    // instead of ctx.spawn()-ing them. This is the frontier analog of recurse's
    // ctx.saturated(), but the comparison is INVERTED — recurse coarsens when
    // OVER-saturated (stop over-spawning); a frontier's launch overhead only
    // bites when UNDER-saturated (a thin round still pays a full kernel +
    // controller launch). Configured on the operator via .saturate<W>() /
    // .saturate(); this is a pure accessor over operator config + round width.
    //
    // SAFE only for tree / DAG-free expansions where each node is reached once.
    // A graph BFS with a shared visited-set must NOT local-expand: a thread
    // draining descendants serially cannot see other threads' concurrent
    // visited marks, so it would re-visit / duplicate. Calling .saturate() is
    // the user asserting the expansion is fold-safe.
    __device__ bool undersaturated() const {
        return (saturate == 0xFFFFFFFFu) ? (frontier_width < wave)
             : (saturate != 0)           ? (frontier_width < saturate)
             :                             false;
    }

    // The OVER-saturation partner to undersaturated(), and the DIRECT analog of
    // recurse's ctx.saturated(): true once this round's frontier is WIDE enough
    // to fill the GPU. For a FAN-OUT tree (n_queens, backtracking search) the
    // frontier is thin only near the root and wide everywhere else, so the win
    // is the reverse of a chain's — once saturated, stop spawning and let each
    // thread finish its subtree with a LOCAL DFS. That drops the frontier's
    // per-node cost on the wide rounds: no buffer round-trips, no per-child
    // atomicAdd on next_count. This is the classic hybrid BFS→DFS switch.
    //
    // Same fold-safety rule as undersaturated(): safe for tree/DAG-free search
    // (each node reached once); calling .saturate() asserts it.
    __device__ bool saturated() const {
        return (saturate == 0xFFFFFFFFu) ? (frontier_width >= wave)
             : (saturate != 0)           ? (frontier_width >= saturate)
             :                             false;
    }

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

    // Team-collective allocation (offset broadcast keeps the pointer shared-provable;
    // see smem_allocator::allocate(n, team)).
    template<typename Group>
    __device__ __forceinline__ void* allocate(uint32_t n_bytes, Group& team) {
        return shared_allocator.allocate(n_bytes, team);
    }

    /**
     * @brief Reserve N slots in the next frontier. Returns base index.
     */
    __device__ uint32_t reserve(uint32_t n) {
#ifdef ANDES_WARP_AGG_APPEND
        // OpenCilk-reducer / Parlay-collect: coalesce the warp's divergent
        // per-neighbor reservations into ONE atomicAdd on next_count.
        return andes::warp_reserve_any_u32(next_count, n);
#else
        return atomicAdd(next_count, n);
#endif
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
#ifdef ANDES_WARP_AGG_APPEND
        // OpenCilk-reducer style: coalesce the warp's single-child spawns into
        // ONE atomicAdd on next_count; each lane still gets a unique slot.
        uint32_t base = andes::warp_coalesced_atomic_add_u32(next_count, 1u);
#else
        uint32_t base = atomicAdd(next_count, 1);
#endif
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
#ifdef ANDES_WARP_AGG_APPEND
        uint32_t base = andes::warp_reserve_any_u32(next_count, n);
#else
        uint32_t base = atomicAdd(next_count, n);
#endif
        for (uint32_t i = 0; i < n; i++) {
            if (base + i < next_capacity) {
                next_buffer[base + i] = make_arg_pack(new_args...);
            }
        }
    }
};

// Forward declaration for mutual recursion
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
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
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_controller(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control
) {
    ANDES_FPROF_SPAN(C_CTRL);   // profiled as framework (controller), not frontier work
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
        // Each thread handles Grain contiguous entries, so a block covers
        // tpb*Grain entries — launch that many fewer blocks (board batching).
        uint64_t units_per_block = (uint64_t)tpb * Grain;
        uint64_t blocks_needed = ((uint64_t)next_n + units_per_block - 1) / units_per_block;
        uint32_t n_blocks = (uint32_t)blocks_needed;

        frontier_kernel<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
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
         uint32_t ExecBlockSize, uint32_t Grain, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_kernel(
    Lambda func,
    FrontierControlBlock<ArgPackType>* control,
    uint32_t n_entries
) {
    ANDES_FPROF_SPAN(C_FRONT);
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

    // Seed the undersaturation signal: this round's width (n_entries) vs ~one
    // GPU wave of tasks (control->wave, computed at launch). saturate comes from
    // the operator's .saturate<W>() config. See FrontierContext::undersaturated().
    {
        ctx.frontier_width = n_entries;
        ctx.wave           = control->wave;
        ctx.saturate       = control->saturate;
    }

    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if constexpr (bs == 1) {
        // Board batching: each thread processes Grain contiguous entries. The
        // controller launches Grain× fewer blocks, so per-entry dispatch is
        // amortized (matches the GRAIN coarsening of a hand-rolled wavefront).
        // Grain==1 reduces to one entry per thread.
        uint64_t start = global_tid * (uint64_t)Grain;
        for (uint32_t g = 0; g < Grain; g++) {
            uint64_t idx = start + g;
            if (idx >= n_entries) break;
            ctx.my_tid = idx;
            ctx.filter_passed = true;   // reset per entry (kill_task clears it)
            auto result = current[idx].apply_with_context(func, ctx);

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
        frontier_controller<Lambda, BlockSize, ArgPackType, ExecBlockSize, Grain,
                            TaskPathType, ExecutorType, ContinuationIndex,
                            InitialArgsTuple>
            <<<1, 1, 0, cudaStreamTailLaunch>>>(func, control);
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
         uint32_t Saturate, uint32_t Grain,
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
    control->saturate = Saturate;
    {
        // ~one GPU wave of tasks = FULL occupancy (num_sms × maxThreadsPerSM),
        // divided by threads-per-task, NOT one block per SM. This is the auto
        // (.saturate()) knee: the frontier should coarsen to serial work only
        // once there is enough work to fill EVERY resident thread — one
        // block/SM (the old value) under-saturates the serial round ~(occupancy)×
        // and switches far too early (measured ~5× too small on n_queens).
        uint32_t threads_per_task = (BlockSize == 0) ? 1u : BlockSize;
        control->wave = (executor->num_sms * executor->max_threads_per_sm) / threads_per_task;
        if (control->wave == 0) control->wave = 1;
    }

    // Seed: single entry with initial args
    control->buffers[0][0] = initial_args;

    __threadfence();

    constexpr uint32_t ebs = ExecutorType::ExecutorBlockSize;
    uint32_t tpb = ebs / BlockSize;
    if (tpb == 0) tpb = 1;
    uint32_t n_blocks = 1;

    frontier_kernel<Lambda, BlockSize, AP, ebs, Grain,
                    TaskPathType, ExecutorType,
                    ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
            func, control, 1);
}

} // namespace andes

#endif // ANDES_FRONTIER_CUH
