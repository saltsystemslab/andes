// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file wave.cuh
 * @brief Self-relaunching wavefront with light and sync selector modes
 *
 * Two selector modes:
 * - Light (default): selector runs at block 0 thread 0 after functor.
 *   No threadfence, no atomic counter. For selectors that only read args.
 * - Sync (wrap with wave_sync()): selector runs on the last block to finish
 *   after __threadfence. For selectors that read functor-written global state.
 *
 * Usage:
 *   flow(executor).wave(func, selector)              // light
 *   flow(executor).wave(func, wave_sync(selector))   // sync
 */
#ifndef ANDES_WAVE_CUH
#define ANDES_WAVE_CUH

#include <andes/utils/flow_profile.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/core/submission_handle.cuh>
#include <cooperative_groups.h>
#include <andes/utils/andes_assert.cuh>

namespace andes {

// Defined in core/task.cuh; complete wherever a wave functor is instantiated.
template<uint32_t BS> struct LightBlockTeam;

struct ReducerMetadataBase;

/// Map ArgPack<Args...> -> DeviceFuture<Args...>. Used when a terminal wave
/// must resolve a future allocated by its caller (e.g. while_loop body).
template<typename T>
struct ArgPackToDeviceFuture;

template<typename... Args>
struct ArgPackToDeviceFuture<ArgPack<Args...>> {
    using type = DeviceFuture<Args...>;
};

/// Tag wrapper: marks a selector as needing full block synchronization
template<typename S>
struct WaveSyncSelector {
    S selector;
    static constexpr bool needs_sync = true;
};

template<typename S>
__host__ __device__ WaveSyncSelector<S> wave_sync(S s) { return {s}; }

/// Tag wrapper: marks a selector as not depending on the current phase's output.
/// Static selectors can be pre-evaluated, enabling batched CDP2 tail-launches.
template<typename S>
struct WaveStaticSelector {
    S selector;
    static constexpr bool is_static = true;
};

template<typename S>
__host__ __device__ WaveStaticSelector<S> wave_static(S s) { return {s}; }

/// Trait to detect sync selectors
template<typename T> struct is_wave_sync : std::false_type {};
template<typename S> struct is_wave_sync<WaveSyncSelector<S>> : std::true_type {};

/// Trait to detect static selectors
template<typename T> struct is_wave_static : std::false_type {};
template<typename S> struct is_wave_static<WaveStaticSelector<S>> : std::true_type {};

// How many waves one parent pre-queues per batch. 32 == one warp, so the
// strided enqueue that preserves execution order (see wave_issue_batch) stays
// within a single warp; going wider races two warps and scrambles the order.
static constexpr int WAVE_BATCH = 32;

template<typename ArgPackType>
struct WaveControlBlock {
    ArgPackType args;
    uint32_t n_threads;
    uint32_t blocks_done;    // only used in sync mode

    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;
    bool is_batch_tail;  // true = last wave in a static batch, should re-batch

    // Per-batch schedule, filled by the enqueuer's lane 0 (sequential selector
    // eval) and read by all 32 lanes (parallel launch issue). Global (not smem)
    // so a large ArgPack doesn't pressure the functor's shared budget. Only the
    // serial re-batcher touches these, so no cross-wave contention.
    ArgPackType sched_args[WAVE_BATCH];
    uint32_t sched_n[WAVE_BATCH];
    uint32_t sched_nb[WAVE_BATCH];
};

template<uint32_t BlockSize, typename ArgPackType>
struct WaveContext {
    smem_allocator shared_allocator;
    uint64_t my_tid;
    uint32_t block_id;
    bool filter_passed;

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
    // Users who want cooperative tiles within a block call this with the
    // tile width they need — N must be a power-of-2 divisor of block_size.
    // Opt-in lightweight whole-block team (see andes::LightBlockTeam in
    // core/task.cuh): sync()/shfl() lower to __syncthreads() + a shared-memory
    // broadcast instead of the cooperative_groups tiled_partition<BS> path, whose
    // multi-warp tile barrier is materially slower for BS>32 on sync-heavy tasks
    // (and more so on Blackwell). Mirrors LightCtx/TaskPathContext::
    // get_full_block_team. Spans the WHOLE CUDA block, so it is only correct when
    // the executor packs exactly one task per block (ExecutorBlockSize == BS);
    // ExpectBS must equal the wave's .block<N>() (compile error otherwise) and the
    // one-task-per-block condition is checked at run time.
    template<uint32_t ExpectBS>
    __device__ LightBlockTeam<BlockSize> get_full_block_team() const {
        static_assert(ExpectBS == BlockSize,
            "get_full_block_team<N>(): N must equal the wave's active block_size "
            "(the .block<N>() applied to this wave).");
        andes_assert(blockDim.x == BlockSize,
            "get_full_block_team<", BlockSize, ">() in a wave requires one task per CUDA block "
            "(ExecutorBlockSize == block size); blockDim.x=", blockDim.x, "\n");
        return LightBlockTeam<BlockSize>{};
    }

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
};

/// Helper: unwrap sync selector to get the actual selector functor
template<typename S>
__host__ __device__ auto& unwrap_selector(S& s) {
    if constexpr (is_wave_sync<S>::value) {
        return s.selector;
    } else if constexpr (is_wave_static<S>::value) {
        return s.selector;
    } else {
        return s;
    }
}

/// Forward declaration
template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_kernel(
    Lambda func, Selector selector,
    WaveControlBlock<ArgPackType>* control,
    uint32_t n_logical_tasks,
    uint32_t n_blocks_launched
);

/// Forward declaration (mutually recursive with wave_issue_batch)
template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_static_kernel(
    Lambda func, Selector selector,
    WaveControlBlock<ArgPackType>* control,
    ArgPackType args,
    uint32_t n_logical_tasks,
    uint32_t n_blocks_launched,
    bool is_batch_tail
);

/// Terminal handling shared by the chain (wave_handle_selector) and batch
/// (wave_issue_batch) paths: hand `final_args` to the flow continuation, or —
/// if the wave is terminal — resolve the inherited future and release the
/// parent reducer. Mirrors what FlowTask::run does for any terminal operator.
template<typename ArgPackType, typename Lambda, uint32_t BlockSize, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void wave_finalize(WaveControlBlock<ArgPackType>* control, ArgPackType final_args) {
    auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
    auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
    if constexpr (ContinuationIndex < TaskPathType::task_count) {
        auto* next = tp->template createNextTask<ContinuationIndex, InitialArgsTuple>(
            final_args,
            reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
            control->future_ptr, control->carry_ptr,
            reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr), true);
        if (next != nullptr) exec->submit(next, 0);
    } else {
        if (control->future_ptr != nullptr) {
            using FutureT = typename ArgPackToDeviceFuture<ArgPackType>::type;
            auto* future = reinterpret_cast<FutureT*>(control->future_ptr);
            future->set(argpack_to_tuple(final_args));
        }
        if (control->parent_reducer_ptr != nullptr) {
            atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                control->parent_reducer_ptr)->pending_defers, 1);
        }
    }
}

// Enqueue toggle: 1 = 32-lane strided warp issue (fast, relies on warp issuing
// its launches in lane order — empirically exact for one warp on sm_90/sm_120);
// 0 = single-thread issue (spec-safe, ~6.5x slower enqueue). Overridable.
#ifndef ANDES_WAVE_STRIDED_ENQUEUE
#define ANDES_WAVE_STRIDED_ENQUEUE 1
#endif

/// Batch-issue the next (up to WAVE_BATCH) data-independent waves of a light/
/// static selector. Called by block 0 of the finishing wave. Lane 0 evaluates
/// the (sequential) selector to precompute each round's args + grid size into
/// the control block; then all 32 lanes issue their round onto
/// cudaStreamTailLaunch. A single warp issues in lane order, so the tail-launch
/// stream executes the rounds in schedule order (dependency-preserving) while
/// paying the launch cost in parallel. The last round of a full batch carries
/// is_batch_tail=true and re-batches when it runs; a batch that hits selector
/// termination finalizes here and frees the control block.
template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void wave_issue_batch(
    Lambda& func, Selector& selector,
    WaveControlBlock<ArgPackType>* control,
    ArgPackType start_args
) {
    // Callers gate whether to re-batch (wave_kernel: control->is_batch_tail;
    // wave_static_kernel: its is_batch_tail param); here we only need warp 0.
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;

    constexpr uint32_t bs = BlockSize;
    uint32_t tpb = ExecBlockSize / bs;
    if (tpb == 0) tpb = 1;
    const unsigned FULL = 0xffffffffu;
    int lane = threadIdx.x;

    // Phase 1 (lane 0): sequential selector eval -> per-round schedule. term_args
    // is the arg state AFTER the terminating selector call, which is exactly what
    // the chain path (wave_handle_selector) hands the continuation on terminate.
    int count = 0;
    int terminated = 0;
    ArgPackType term_args = start_args;
    if (lane == 0) {
        ArgPackType a = start_args;
        int b = 0;
        for (; b < WAVE_BATCH; b++) {
            auto& real_sel = unwrap_selector(selector);
            uint32_t next_n = a.apply_mut(real_sel);
            if (next_n == 0) { terminated = 1; term_args = a; break; }
            control->sched_args[b] = a;
            control->sched_n[b] = next_n;
            uint64_t bn = ((uint64_t)next_n + tpb - 1) / tpb;
            control->sched_nb[b] = bn < control->max_blocks ? (uint32_t)bn : control->max_blocks;
        }
        count = b;
    }
    // Make lane 0's schedule writes visible to the whole warp, then broadcast
    // the loop-control scalars.
    __threadfence_block();
    count = __shfl_sync(FULL, count, 0);
    terminated = __shfl_sync(FULL, terminated, 0);
    __syncwarp(FULL);

#if ANDES_WAVE_STRIDED_ENQUEUE
    // Phase 2 (all lanes): lane t issues round t. One warp -> issue order == lane
    // order == schedule order, so the tail-launch stream runs them in order.
    if (lane < count) {
        bool is_last = (!terminated) && (lane == count - 1);
        wave_static_kernel<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                           TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
            <<<control->sched_nb[lane], ExecBlockSize, control->smem_bytes,
               cudaStreamTailLaunch>>>(
                func, selector, control,
                control->sched_args[lane], control->sched_n[lane],
                control->sched_nb[lane], is_last);
    }
#else
    if (lane == 0) {
        for (int b = 0; b < count; b++) {
            bool is_last = (!terminated) && (b == count - 1);
            wave_static_kernel<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                               TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                <<<control->sched_nb[b], ExecBlockSize, control->smem_bytes,
                   cudaStreamTailLaunch>>>(
                    func, selector, control,
                    control->sched_args[b], control->sched_n[b],
                    control->sched_nb[b], is_last);
        }
    }
#endif

    if (lane == 0 && terminated) {
        // Hand the continuation the post-terminating args, matching the chain
        // path (wave_handle_selector) exactly.
        wave_finalize<ArgPackType, Lambda, BlockSize, ExecBlockSize,
                      TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
            control, term_args);
        control->is_batch_tail = false;
        andes::global_free(control);
    }
}

/// Helper: run selector and handle relaunch or termination
template<typename Selector, typename ArgPackType,
         typename Lambda, uint32_t BlockSize, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void wave_handle_selector(
    Lambda& func, Selector& selector,
    WaveControlBlock<ArgPackType>* control,
    uint32_t n_blocks_launched
) {
    auto& real_selector = unwrap_selector(selector);
    uint32_t next_n = control->args.apply_mut(real_selector);

    if (next_n > 0) {
        control->n_threads = next_n;
        constexpr uint32_t bs = BlockSize;
        uint32_t tpb = ExecBlockSize / bs;
        if (tpb == 0) tpb = 1;
        uint64_t blocks_needed = ((uint64_t)next_n + tpb - 1) / tpb;
        uint32_t n_blocks = blocks_needed < control->max_blocks
            ? (uint32_t)blocks_needed : control->max_blocks;

        wave_kernel<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                    TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
            <<<n_blocks, ExecBlockSize, control->smem_bytes,
               cudaStreamTailLaunch>>>(func, selector, control, next_n, n_blocks);
    } else {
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
            // Wave is the terminal stage of its flow chain. Mirror what
            // FlowTask::run does for any other terminal operator: write
            // control->args into the inherited future before decrementing
            // the parent reducer. Without this, a while_loop body whose
            // last holder is a wave never resolves its subflow_future, so
            // the deferred condition task is stuck in the holder queue and
            // assert_tasks_drained() fires.
            if (control->future_ptr != nullptr) {
                using FutureT = typename ArgPackToDeviceFuture<ArgPackType>::type;
                auto* future = reinterpret_cast<FutureT*>(control->future_ptr);
                future->set(argpack_to_tuple(control->args));
            }
            if (control->parent_reducer_ptr != nullptr) {
                atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                    control->parent_reducer_ptr)->pending_defers, 1);
            }
        }

        andes::global_free(control);
    }
}

/// Static wave kernel — args in kernel params, no per-wave alloc.
template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_static_kernel(
    Lambda func, Selector selector,
    WaveControlBlock<ArgPackType>* control,
    ArgPackType args,
    uint32_t n_logical_tasks,
    uint32_t n_blocks_launched,
    bool is_batch_tail
) {
    ANDES_FPROF_SPAN(C_WAVE);
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);
    constexpr uint32_t bs = BlockSize;
    uint32_t tasks_per_block = blockDim.x / bs;
    uint32_t block_rank = threadIdx.x % bs;
    uint32_t local_task = threadIdx.x / bs;

    WaveContext<BlockSize, ArgPackType> ctx{allocator, 0, block_rank, true};
    for (uint64_t base = blockIdx.x * tasks_per_block;
         base < n_logical_tasks;
         base += gridDim.x * tasks_per_block) {
        uint64_t lt = base + local_task;
        if (lt < n_logical_tasks && local_task < tasks_per_block) {
            ctx.my_tid = lt;
            ctx.filter_passed = true;
            args.apply_with_context(func, ctx);
        }
        __syncthreads();
        if (threadIdx.x == 0) allocator.reset();
        __syncthreads();
    }

    // This round is the re-batcher for its batch: pre-queue the next batch of
    // waves (strided warp issue), resuming the selector from this round's args.
    if (is_batch_tail) {
        if (blockIdx.x == 0 && threadIdx.x == 0) control->args = args;
        wave_issue_batch<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                         TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
            func, selector, control, args);
    }
}

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_kernel(
    Lambda func, Selector selector,
    WaveControlBlock<ArgPackType>* control,
    uint32_t n_logical_tasks,
    uint32_t n_blocks_launched
) {
    ANDES_FPROF_SPAN(C_WAVE);
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    constexpr uint32_t bs = BlockSize;
    uint32_t tasks_per_block = blockDim.x / bs;
    uint32_t local_task = threadIdx.x / bs;
    uint32_t block_rank = threadIdx.x % bs;

    WaveContext<BlockSize, ArgPackType> ctx{
        allocator, 0, block_rank, true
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

    if constexpr (is_wave_sync<Selector>::value) {
        // Sync mode: selector reads this phase's global output, so it must run
        // AFTER the whole grid completes (last block, post-threadfence) and the
        // schedule is data-dependent — chain one wave at a time.
        __threadfence();
        __shared__ bool is_last_block;
        if (threadIdx.x == 0) {
            uint32_t finished = atomicAdd(&control->blocks_done, 1) + 1;
            is_last_block = (finished == n_blocks_launched);
        }
        __syncthreads();
        if (is_last_block && threadIdx.x == 0) {
            control->blocks_done = 0;
            wave_handle_selector<Selector, ArgPackType, Lambda, BlockSize, ExecBlockSize,
                                 TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                func, selector, control, n_blocks_launched);
        }
    } else {
        // Light or static selector: it only reads args (never this phase's
        // output), so the whole schedule is data-independent and can be
        // BATCH-issued (pre-queued tail launches) instead of chained one wave at
        // a time — pre-queued grids hand off ~7x faster than a self-relaunch
        // chain. Transparent: a light selector gets batching just by being light
        // (wave_static() is now only an explicit alias). block 0 issues.
        if (control->is_batch_tail) {
            wave_issue_batch<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                             TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                func, selector, control, control->args);
        }
    }
}

template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename Selector, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_wave(
    Lambda func, Selector selector,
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
    control->blocks_done = 0;
    control->task_path = task_path;
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();
    control->is_batch_tail = true;  // first wave always re-batches

    constexpr uint32_t bs = BlockSize;
    constexpr uint32_t ebs = ExecutorType::ExecutorBlockSize;
    uint32_t tpb = ebs / bs;
    if (tpb == 0) tpb = 1;
    uint64_t blocks_needed = ((uint64_t)n_threads + tpb - 1) / tpb;
    uint32_t n_blocks = blocks_needed < control->max_blocks
        ? (uint32_t)blocks_needed : control->max_blocks;

    wave_kernel<Lambda, Selector, BlockSize, AP, ebs,
                TaskPathType, ExecutorType,
                ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ebs, smem_bytes, cudaStreamFireAndForget>>>(
            func, selector, control, n_threads, n_blocks);
}

} // namespace andes

#endif // ANDES_WAVE_CUH
