// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file wave.cuh
 * @brief Device-side waves chained by CDP2 tail launch: single-function and
 *        multi-function forms, with light/static and sync selector modes.
 *
 * Selector modes:
 * - Light (default) / wave_static(): the selector depends only on the carried
 *   args, so the schedule is evaluated ahead of time and up to WAVE_BATCH
 *   waves are issued as one batch of tail launches.
 * - Sync (wrap with wave_sync()): the selector runs after the previous wave
 *   completed (last block, after __threadfence) and may read what it wrote.
 *
 * Usage:
 *   flow(rt).wave(func, selector)                      // light
 *   flow(rt).wave(func, wave_sync(selector))           // sync
 *   flow(rt).wave(A, a_sel, B, b_sel)                  // fixed cycle A, B, A, ...
 *   flow(rt).wave(wave_phases(A, B), schedule)         // schedule -> WaveStep{fn, n}
 *
 * See docs/concepts/wave-frontier.md.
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
#include <andes/utils/stop_token.cuh>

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
    // The flow's effective stop scope (TaskPathBase::stop_), copied at launch:
    // once it stops, the selector / schedule reports 0, so no further waves are
    // issued (already-issued phases of the current batch still run).
    stop_state* stop = nullptr;
    // Executor round of the task that launched the wave. The wave (a chain of
    // tail launches under that task) completes before the executor's next
    // round, so its continuation is submitted for exactly that round -- the
    // queue the next round runs, as a task of the launching round would.
    uint32_t launch_round = 0;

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

    // The flow's stop scope (utils/stop_token.cuh), set by the wave kernels.
    stop_state* stop_ = nullptr;

    __device__ uint64_t get_task_id() const { return my_tid; }
    __device__ uint32_t get_block_rank() const { return block_id; }
    __device__ void kill_task() { filter_passed = false; }
    /// Stop scope of the flow: once stopped, no further waves are issued.
    __device__ bool stop_requested() const { return stop_detail::is_stopped(stop_); }
    __device__ void request_stop() const { stop_detail::request(stop_); }
    __device__ stop_token get_stop_token() const { return stop_token{stop_}; }
    __device__ stop_reason get_stop_reason() const { return stop_token{stop_}.reason(); }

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
        if (next != nullptr) exec->submit(next, control->launch_round);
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
        const bool stopped = stop_detail::is_stopped(control->stop);   // once per batch, not per wave
        for (; b < WAVE_BATCH; b++) {
            auto& real_sel = unwrap_selector(selector);
            uint32_t next_n = stopped ? 0u : a.apply_mut(real_sel);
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
    uint32_t next_n = stop_detail::is_stopped(control->stop) ? 0u : control->args.apply_mut(real_selector);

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
                exec->submit(next, control->launch_round);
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
    ctx.stop_ = control->stop;   // stop polls live in the issuer / selector, not in phase kernels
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
    ctx.stop_ = control->stop;   // stop polls live in the issuer / selector, not in phase kernels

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

// ============================================================================
// Multi-function waves: run waves of several functions in a scheduled order.
//
//   flow.wave(A, a_sel, B, b_sel, ...)              // fixed cycle A -> B -> ...
//   flow.wave(wave_phases(A, B, ...), schedule)     // schedule picks each phase
//
// a_sel(args&...) -> uint32_t: the next A phase's thread count (0 = stop), run
// when the cycle reaches A. schedule(args&...) -> WaveStep{fn, n}: which function
// runs next and with how many threads (n == 0 = stop). Wrap a selector or the
// schedule in wave_sync(...) when it reads what the previous phase wrote.
//
// Kernels: every function compiles to its own wave_phase_kernel<I> -- the grid
// loop and that functor only (its own registers; no selector or dispatch code).
// All choosing happens in wave_multi_issuer, a one-warp kernel that evaluates the
// schedule for a batch (WAVE_BATCH phases for a data-independent schedule, 1 for
// wave_sync), issues the phases onto the tail-launch stream -- one uniform
// cudaLaunchDeviceV2 per lane, so mixed functions keep lane (= schedule) order --
// then queues itself (or the finish kernel) behind them. For a cycle the order is
// fixed at compile time; only the issuer computes cursor % L. Each phase starts
// after the previous phase's grid completes, so a phase (or a sync schedule)
// sees everything the previous phase wrote.
// ============================================================================
// Route single-function waves with a light/static selector through the
// multi-function machinery (lean phase kernel, batched issuer). wave_sync waves
// keep the chained single-function path. 0 restores the old batched path.
#ifndef ANDES_WAVE_SINGLE_VIA_MULTI
#define ANDES_WAVE_SINGLE_VIA_MULTI 1
#endif
// Grid cap of a lean wave phase kernel (blocks); beyond it the phase grid-strides.
#ifndef ANDES_WAVE_PHASE_MAX_BLOCKS
#define ANDES_WAVE_PHASE_MAX_BLOCKS 0x7FFFFFFFu
#endif
// One schedule step: run function `fn` with `n` threads (n == 0: stop). With
// `pause`, the issuer ends the current batch after this phase and evaluates the
// next step only once every issued phase has completed -- so a light schedule
// may read results at that point (issue ahead, then check).
struct WaveStep { uint32_t fn; uint32_t n; bool pause = false; };

template<typename... Fs>
struct WavePhases {
    CudaTuple<Fs...> fns;
    static constexpr uint32_t count = (uint32_t)sizeof...(Fs);
    // Type-tracing stub only (a wave forwards its arguments unchanged); the
    // phases themselves run through wave_phase_kernel<I>.
    template<typename Ctx, typename... A>
    __device__ CudaTuple<> operator()(Ctx&, A...) const { return CudaTuple<>(); }
};
template<typename... Fs>
__host__ __device__ WavePhases<Fs...> wave_phases(Fs... fs) {
    static_assert(sizeof...(Fs) >= 1, "wave_phases needs at least one function");
    return WavePhases<Fs...>{CudaTuple<Fs...>(fs...)};
}

/// Fixed cyclic schedule: function i runs when cursor % L == i; its selector
/// (sels.get<i>) returns the phase's thread count, 0 = stop.
template<typename... Sels>
struct WaveCycle { CudaTuple<Sels...> sels; };

template<typename T> struct is_wave_phases : std::false_type {};
template<typename... Fs> struct is_wave_phases<WavePhases<Fs...>> : std::true_type {};
template<typename T> struct is_wave_cycle : std::false_type {};
template<typename... S> struct is_wave_cycle<WaveCycle<S...>> : std::true_type {};

/// A single-function wave with a light/static selector, routed through the
/// multi-function machinery: the first phase runs with the launching task's
/// thread count, then the selector (called after each phase, as on the chained
/// path) returns the next count. Keeps the single-function semantics exactly.
template<typename S>
struct WaveSingleSchedule { S selector; };
template<typename T> struct is_wave_single_schedule : std::false_type {};
template<typename S> struct is_wave_single_schedule<WaveSingleSchedule<S>> : std::true_type {};

/// A schedule is data-dependent (chained, one phase per batch) when it -- or, for
/// a cycle, any of its selectors -- is wrapped in wave_sync().
template<typename S> struct wave_schedule_is_sync : is_wave_sync<S> {};
template<typename... S> struct wave_schedule_is_sync<WaveCycle<S...>>
    : std::bool_constant<(is_wave_sync<S>::value || ...)> {};

template<typename Phases, typename Sched, typename AP>
struct MultiWaveControl : WaveControlBlock<AP> {
    using phases_type = Phases;
    using sched_type  = Sched;
    using args_type   = AP;
    Phases   phases;
    Sched    sched;
    uint32_t cursor;                      // cycle position (WaveCycle only)
    uint32_t sched_fn[WAVE_BATCH];
    __device__ MultiWaveControl(Phases p, Sched s) : WaveControlBlock<AP>(), phases(p), sched(s), cursor(0) {}
};

/// Kernel parameters of phase I: the functor travels by value (parameter space),
/// like any kernel argument; nothing is read from the control block.
template<typename AP, typename F>
struct WavePhaseParams {
    AP       args;
    uint32_t n;
    uint32_t smem_bytes;
    stop_state* stop;       // the flow's stop scope (nullptr = none)
    F        func;
};

template<size_t I, typename Ctrl>
using wave_phase_fn_t = std::decay_t<decltype(std::declval<typename Ctrl::phases_type&>().fns.template get<I>())>;

template<size_t I, typename Ctrl, uint32_t BlockSize>
__global__ void wave_phase_kernel(WavePhaseParams<typename Ctrl::args_type, wave_phase_fn_t<I, Ctrl>> p) {
    ANDES_FPROF_SPAN(C_WAVE);
    using AP = typename Ctrl::args_type;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], p.smem_bytes);
    constexpr uint32_t bs = BlockSize;
    const uint32_t tasks_per_block = blockDim.x / bs;
    const uint32_t block_rank = threadIdx.x % bs;
    const uint32_t local_task = threadIdx.x / bs;
    auto func = p.func;
    WaveContext<BlockSize, AP> ctx{allocator, 0, block_rank, true};
    // No stop poll here: it would add registers to every phase kernel (measured
    // 48 -> 58 on Smith-Waterman, 5 -> 4 blocks/SM). The issuer checks before
    // each batch, so a stop takes effect within one batch of phases.
    ctx.stop_ = p.stop;
    const uint64_t n_tasks = p.n;
    for (uint64_t base = blockIdx.x * tasks_per_block; base < n_tasks; base += gridDim.x * tasks_per_block) {
        const uint64_t lt = base + local_task;
        if (lt < n_tasks && local_task < tasks_per_block) {
            ctx.my_tid = lt;
            ctx.filter_passed = true;
            p.args.apply_with_context(func, ctx);
        }
        __syncthreads();
        if (threadIdx.x == 0) allocator.reset();
        __syncthreads();
    }
}

/// Next schedule step. Cycle: function cursor % L (selector chosen by a
/// compile-time unrolled compare chain). Otherwise the user schedule returns it.
template<typename Ctrl>
__device__ WaveStep wave_multi_next(Ctrl* control, typename Ctrl::args_type& args) {
    using Sched = typename Ctrl::sched_type;
    if constexpr (is_wave_cycle<Sched>::value) {
        constexpr uint32_t L = Ctrl::phases_type::count;
        const uint32_t fn = control->cursor % L;
        uint32_t n = 0;
        [&]<size_t... Is>(std::index_sequence<Is...>) {
            ((fn == Is ? (n = (uint32_t)args.apply_mut(unwrap_selector(control->sched.sels.template get<Is>())), true) : false) || ...);
        }(std::make_index_sequence<L>{});
        control->cursor++;
        return WaveStep{fn, n};
    } else if constexpr (is_wave_single_schedule<Sched>::value) {
        if (control->cursor++ == 0) return WaveStep{0, control->n_threads};
        return WaveStep{0, (uint32_t)args.apply_mut(unwrap_selector(control->sched.selector))};
    } else {
        return args.apply_mut(unwrap_selector(control->sched));
    }
}

template<typename Ctrl, uint32_t BlockSize, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType, size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_multi_finish(Ctrl* control, typename Ctrl::args_type final_args) {
    wave_finalize<typename Ctrl::args_type, typename Ctrl::phases_type, BlockSize, ExecBlockSize,
                  TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
        static_cast<WaveControlBlock<typename Ctrl::args_type>*>(control), final_args);
    control->~Ctrl();
    andes::global_free(control);
}

template<typename Ctrl, uint32_t BlockSize, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType, size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_multi_issuer(Ctrl* control) {
    using AP = typename Ctrl::args_type;
    constexpr uint32_t L = Ctrl::phases_type::count;
    constexpr int B = wave_schedule_is_sync<typename Ctrl::sched_type>::value ? 1 : WAVE_BATCH;
    const unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    constexpr uint32_t tpb = (ExecBlockSize / BlockSize) ? (ExecBlockSize / BlockSize) : 1u;

    // Lane 0: evaluate the schedule for this batch (sequential, args evolve).
    int count = 0, terminated = 0;
    if (lane == 0) {
        AP a = control->args;
        int b = 0;
        // A stopped flow issues no more waves (checked once per batch).
        const bool stopped = stop_detail::is_stopped(control->stop);
        if (stopped) terminated = 1;
        for (; b < B && !stopped; ++b) {
            const WaveStep st = wave_multi_next(control, a);
            if (st.n == 0) { terminated = 1; break; }
            andes_assert(st.fn < L, "wave schedule returned function index ", st.fn, " >= ", L, "\n");
            control->sched_args[b] = a;
            control->sched_n[b]    = st.n;
            control->sched_fn[b]   = st.fn;
            // Lean phase kernels get one block per task-group (grid-stride only
            // past ANDES_WAVE_PHASE_MAX_BLOCKS): the executor-wide max_blocks()
            // cap forced a grid-stride tail that cost ~5% on a 66k-block phase
            // (PageRank, d4067). The phase kernel holds no per-block state, so
            // extra blocks cost nothing. (The self-relaunching sync wave_kernel
            // keeps max_blocks: its per-block cost grows with the grid.)
            const uint64_t nb = ((uint64_t)st.n + tpb - 1) / tpb;
            control->sched_nb[b]   = nb < ANDES_WAVE_PHASE_MAX_BLOCKS ? (uint32_t)nb : ANDES_WAVE_PHASE_MAX_BLOCKS;
            if (st.pause) { ++b; break; }   // end the batch here; resume after it completes
        }
        control->args = a;          // where the next batch (or the continuation) resumes
        count = b;
    }
    __threadfence_block();
    count = __shfl_sync(FULL, count, 0);
    terminated = __shfl_sync(FULL, terminated, 0);
    __syncwarp(FULL);

    // All lanes: lane t issues phase t through one uniform launch call, so the
    // tail-launch stream receives the phases in lane (= schedule) order.
    if (lane < count) {
        const uint32_t fn = control->sched_fn[lane];
        void* kfn = nullptr;
        [&]<size_t... Is>(std::index_sequence<Is...>) {
            ((fn == Is ? (kfn = (void*)&wave_phase_kernel<Is, Ctrl, BlockSize>, true) : false) || ...);
        }(std::make_index_sequence<L>{});
        const uint32_t nb = control->sched_nb[lane];
        void* buf = cudaGetParameterBufferV2(kfn, dim3(nb), dim3(ExecBlockSize), control->smem_bytes);
        [&]<size_t... Is>(std::index_sequence<Is...>) {
            ((fn == Is ? (new (buf) WavePhaseParams<AP, wave_phase_fn_t<Is, Ctrl>>{
                              control->sched_args[lane], control->sched_n[lane], control->smem_bytes,
                              control->stop, control->phases.fns.template get<Is>()}, true) : false) || ...);
        }(std::make_index_sequence<L>{});
        cudaLaunchDeviceV2(buf, cudaStreamTailLaunch);
    }
    __syncwarp(FULL);

    // Behind the batch: the next issuer, or -- once the schedule stopped -- the
    // finish kernel (continuation / future, then frees the control block after
    // every phase of the last batch has run).
    if (lane == 0) {
        if (!terminated)
            wave_multi_issuer<Ctrl, BlockSize, ExecBlockSize, TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                <<<1, 32, 0, cudaStreamTailLaunch>>>(control);
        else
            wave_multi_finish<Ctrl, BlockSize, ExecBlockSize, TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                <<<1, 1, 0, cudaStreamTailLaunch>>>(control, control->args);
    }
}

template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Phases, typename Sched, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_multi_wave(
    Phases phases, Sched sched,
    TaskPathType* task_path, ExecutorType* executor,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr, void* future_ptr, void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr, uint32_t smem_bytes, uint32_t n_threads = 0,
    uint32_t launch_round = 0)
{
    using AP = ArgPack<Args...>;
    using Ctrl = MultiWaveControl<Phases, Sched, AP>;
    void* mem = andes::global_malloc(sizeof(Ctrl));
    auto* control = new (mem) Ctrl(phases, sched);
    control->args = initial_args;
    control->n_threads = n_threads;
    control->blocks_done = 0;
    control->task_path = task_path;
    control->stop = stop_detail::task_path_stop(task_path);
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();
    control->is_batch_tail = false;
    control->launch_round = launch_round;
    __threadfence();
    wave_multi_issuer<Ctrl, BlockSize, ExecutorType::ExecutorBlockSize, TaskPathType, ExecutorType,
                      ContinuationIndex, InitialArgsTuple>
        <<<1, 32, 0, cudaStreamFireAndForget>>>(control);
}

template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename Selector, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_wave_single(
    Lambda func, Selector selector,
    TaskPathType* task_path,
    ExecutorType* executor,
    uint32_t n_threads,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes,
    uint32_t launch_round
);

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
    uint32_t smem_bytes,
    uint32_t launch_round = 0
) {
    if constexpr (is_wave_phases<Lambda>::value) {
        // The schedule decides every phase, including the first (n_threads unused).
        (void)n_threads;
        launch_multi_wave<ContinuationIndex, InitialArgsTuple, Lambda, Selector, BlockSize, TaskPathType, ExecutorType>(
            func, selector, task_path, executor, initial_args,
            reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr, smem_bytes, 0u, launch_round);
    } else if constexpr (ANDES_WAVE_SINGLE_VIA_MULTI && !is_wave_sync<Selector>::value) {
        // Light / static selector: lean phase kernel + batched issuer (the
        // functor's kernel carries no selector or batch-issue code).
        // n_threads == 0: the first step is empty, so the wave ends at once and the
        // continuation receives the args (the chained path would launch an empty grid).
        launch_multi_wave<ContinuationIndex, InitialArgsTuple, WavePhases<Lambda>, WaveSingleSchedule<Selector>,
                          BlockSize, TaskPathType, ExecutorType>(
            WavePhases<Lambda>{CudaTuple<Lambda>(func)}, WaveSingleSchedule<Selector>{selector},
            task_path, executor, initial_args,
            reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr, smem_bytes, n_threads, launch_round);
    } else {
        launch_wave_single<ContinuationIndex, InitialArgsTuple, Lambda, Selector, BlockSize, TaskPathType, ExecutorType>(
            func, selector, task_path, executor, n_threads, initial_args,
            reducer_ptr, future_ptr, carry_ptr, parent_reducer_ptr, smem_bytes, launch_round);
    }
}

template<size_t ContinuationIndex, typename InitialArgsTuple,
         typename Lambda, typename Selector, uint32_t BlockSize,
         typename TaskPathType, typename ExecutorType, typename... Args>
__device__ void launch_wave_single(
    Lambda func, Selector selector,
    TaskPathType* task_path,
    ExecutorType* executor,
    uint32_t n_threads,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr,
    void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes,
    uint32_t launch_round
) {
    using AP = ArgPack<Args...>;
    using WCB = WaveControlBlock<AP>;

    void* mem = andes::global_malloc(sizeof(WCB));
    auto* control = new (mem) WCB();
    control->args = initial_args;
    control->n_threads = n_threads;
    control->blocks_done = 0;
    control->task_path = task_path;
    control->stop = stop_detail::task_path_stop(task_path);
    control->executor = executor;
    control->reducer_ptr = reducer_ptr;
    control->future_ptr = future_ptr;
    control->carry_ptr = carry_ptr;
    control->parent_reducer_ptr = parent_reducer_ptr;
    control->smem_bytes = smem_bytes;
    control->max_blocks = executor->max_blocks();
    control->is_batch_tail = true;  // first wave always re-batches
    control->launch_round = launch_round;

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
