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

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/core/submission_handle.cuh>
#include <cooperative_groups.h>

namespace andes {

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

    if (is_batch_tail && blockIdx.x == 0 && threadIdx.x == 0) {
        control->args = args;
        auto batch_args = args;
        constexpr int MAX_BATCH = 64;
        bool terminated = false;
        for (int b = 0; b < MAX_BATCH; b++) {
            auto& real_sel = unwrap_selector(selector);
            uint32_t next_n = batch_args.apply_mut(real_sel);
            if (next_n == 0) {
                auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                if constexpr (ContinuationIndex < TaskPathType::task_count) {
                    auto* nt = tp->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                        args, reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                        control->future_ptr, control->carry_ptr,
                        reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr), true);
                    if (nt) exec->submit(nt, 0);
                } else {
                    // Terminal wave — resolve inherited future before decrement.
                    if (control->future_ptr != nullptr) {
                        using FutureT = typename ArgPackToDeviceFuture<ArgPackType>::type;
                        auto* future = reinterpret_cast<FutureT*>(control->future_ptr);
                        future->set(argpack_to_tuple(args));
                    }
                    if (control->parent_reducer_ptr)
                        atomicSub(&reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr)->pending_defers, 1);
                }
                terminated = true;
                break;
            }
            uint32_t tpb2 = ExecBlockSize / bs;
            if (tpb2 == 0) tpb2 = 1;
            uint64_t bn = ((uint64_t)next_n + tpb2 - 1) / tpb2;
            uint32_t nb = bn < control->max_blocks ? (uint32_t)bn : control->max_blocks;
            bool last = (b == MAX_BATCH - 1);
            // Explicit template args required — the kernel has 9 template
            // parameters, only Lambda/Selector/ArgPackType are deducible
            // from the call arguments. Mirrors the explicit list at line 181
            // for wave_kernel.
            wave_static_kernel<Lambda, Selector, BlockSize, ArgPackType,
                               ExecBlockSize, TaskPathType, ExecutorType,
                               ContinuationIndex, InitialArgsTuple>
                <<<nb, ExecBlockSize, control->smem_bytes, cudaStreamTailLaunch>>>(
                    func, selector, control, batch_args, next_n, nb, last);
        }
        if (terminated) andes::global_free(control);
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

    if constexpr (is_wave_static<Selector>::value) {
        // Static: batch tail spawns next waves with args baked into kernel params
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (control->is_batch_tail) {
                auto batch_args = control->args;
                constexpr int MAX_BATCH = 64;
                bool terminated = false;
                for (int b = 0; b < MAX_BATCH; b++) {
                    auto& real_sel = unwrap_selector(selector);
                    uint32_t next_n = batch_args.apply_mut(real_sel);
                    if (next_n == 0) {
                        auto* tp = reinterpret_cast<TaskPathType*>(control->task_path);
                        auto* exec = reinterpret_cast<ExecutorType*>(control->executor);
                        if constexpr (ContinuationIndex < TaskPathType::task_count) {
                            auto* nt = tp->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                                control->args,
                                reinterpret_cast<ReducerMetadataBase*>(control->reducer_ptr),
                                control->future_ptr, control->carry_ptr,
                                reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr), true);
                            if (nt) exec->submit(nt, 0);
                        } else {
                            // Terminal wave — resolve inherited future before decrement.
                            if (control->future_ptr != nullptr) {
                                using FutureT = typename ArgPackToDeviceFuture<ArgPackType>::type;
                                auto* future = reinterpret_cast<FutureT*>(control->future_ptr);
                                future->set(argpack_to_tuple(control->args));
                            }
                            if (control->parent_reducer_ptr)
                                atomicSub(&reinterpret_cast<ReducerMetadataBase*>(control->parent_reducer_ptr)->pending_defers, 1);
                        }
                        terminated = true;
                        break;
                    }

                    constexpr uint32_t bs = BlockSize;
                    uint32_t tpb = ExecBlockSize / bs;
                    if (tpb == 0) tpb = 1;
                    uint64_t bn = ((uint64_t)next_n + tpb - 1) / tpb;
                    uint32_t nb = bn < control->max_blocks ? (uint32_t)bn : control->max_blocks;

                    // Last in batch gets is_batch_tail=true via control
                    // All batched waves share the same control block pointer
                    // but read their own args from kernel params
                    bool is_last = (b == MAX_BATCH - 1);
                    wave_static_kernel<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                                       TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                        <<<nb, ExecBlockSize, control->smem_bytes,
                           cudaStreamTailLaunch>>>(func, selector, control, batch_args, next_n, nb, is_last);
                }
                if (terminated) {
                    control->is_batch_tail = false;
                    andes::global_free(control);
                }
            }
        }
    } else if constexpr (is_wave_sync<Selector>::value) {
        // Sync mode: last block runs selector after threadfence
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
        // Light/static mode: block 0 thread 0 runs selector, no sync
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            wave_handle_selector<Selector, ArgPackType, Lambda, BlockSize, ExecBlockSize,
                                 TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                func, selector, control, n_blocks_launched);
        }
    }
}

// ---------------------------------------------------------------------------
// INLINE wave driver for backends that cannot host CDP child kernels (the
// persistent-megakernel WorkStealingExecutor). Instead of fire-and-forget
// wave_kernel + cudaStreamTailLaunch relaunch, this runs ONE pass inline on the
// calling task's thread (tid==0/block_id==0), evaluates the selector, and then
// either RE-SUBMITS the wave as a fresh WS task (relaunch) or does the terminal
// future-resolve / parent-reducer decrement — everything flows through
// executor->submit(), no detached kernels, so the WS scheduler tracks it and the
// terminal future actually resolves (fixing wave-in-while-loop).
//
// The whole wave (all passes for this invocation) runs inside ONE run() call:
// loop body-pass -> selector until the selector returns 0, then do the terminal
// continuation / future-resolve exactly once. This mirrors wave_static_kernel's
// MAX_BATCH self-iteration rather than relaunching the FUSED GROUP — relaunching
// via createNextTask<wave_group_index> would re-run the wave's fused
// predecessors (e.g. a preceding .transform()), which is wrong. Looping inline
// re-runs only the wave body, exactly like the CDP wave_kernel relaunch chain.
//
// PHASE A: each pass runs the functor over [0, n_threads) by LOOPING the
// logical_tids on this single thread (correct for any n_threads; optimal only
// for the small/pass_n==1 waves the failing tests use — wider waves get a
// grid-wide pass in a later phase via the WideTaskDesc retire-once finisher).
//
// `ContinuationIndex` (== wave group index + 1) is the downstream stage spawned
// on termination.
template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename Selector, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void ws_inline_wave(
    Lambda func, Selector selector,
    TaskPathType* task_path,
    ExecutorType* executor,
    uint32_t n_threads,
    ArgPack<Args...> args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    smem_allocator pass_alloc)
{
    using AP = ArgPack<Args...>;
    auto& real_selector = unwrap_selector(selector);

    WaveContext<BlockSize, AP> ctx{ pass_alloc, 0, 0, true };
    uint32_t pass_n = n_threads;
    while (pass_n > 0) {
        // ---- run one pass body over [0, pass_n) (single-thread loop, Phase A) ----
        for (uint32_t lt = 0; lt < pass_n; ++lt) {
            ctx.my_tid = lt;
            ctx.filter_passed = true;
            args.apply_with_context(func, ctx);
        }
        if (!pass_alloc.is_null()) pass_alloc.reset();
        __threadfence();   // functor global writes visible to a sync selector
        // ---- selector: next pass width (mutates args in place) ----
        pass_n = args.apply_mut(real_selector);
    }

    // TERMINAL: spawn the continuation, or resolve the inherited future.
    if constexpr (ContinuationIndex < TaskPathType::task_count) {
        auto* next = task_path->template createNextTask<ContinuationIndex, InitialArgsTuple>(
            args, reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr, true);
        if (next != nullptr) executor->submit(next, 0);
    } else {
        if (future_ptr != nullptr) {
            using FutureT = typename ArgPackToDeviceFuture<AP>::type;
            auto* future = reinterpret_cast<FutureT*>(future_ptr);
            future->set(argpack_to_tuple(args));
        }
        if (parent_reducer_ptr != nullptr) {
            atomicSub(&parent_reducer_ptr->pending_defers, 1);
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
