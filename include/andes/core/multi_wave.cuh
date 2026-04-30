/**
 * @file multi_wave.cuh
 * @brief Multi-phase self-relaunching wave for pipeline patterns
 *
 * Extends the wave() system with variadic phases. Each phase is a separate
 * typed kernel with its own functor and selector. Phases chain via CDP2
 * cudaStreamTailLaunch. Each phase's selector returns the thread count for
 * that phase (0 = terminate the chain).
 *
 * Two selector modes per phase:
 * - Light (default): block 0 thread 0 runs the selector after the functor.
 *   All threads execute __threadfence before the selector runs.
 * - Sync (wave_sync()): atomic block counter ensures the last block runs
 *   the selector. Use when the selector reads global state written by the
 *   current phase's functor (e.g., convergence checks).
 *
 * Usage:
 * @code
 *   flow(executor).multi_wave(
 *       wave_phase(Phase0Func{}, Phase0Size{}),
 *       wave_phase(Phase1Func{}, Phase1Size{}),
 *       wave_phase(Phase2Func{}, wave_sync(ConvergeCheck{}))
 *   ).finalize();
 * @endcode
 *
 * The selector for phase I runs after phase I-1's kernel completes.
 * Phase 0's selector runs at launch time to determine the initial grid size.
 * The last phase wraps around to phase 0 if its selector returns nonzero.
 *
 * Grid-stride loops are used when the task count exceeds max_blocks * blockDim.
 *
 * @see wave.cuh for single-phase waves
 * @see frontier.cuh for double-buffered fan-out patterns
 */
#ifndef ANDES_MULTI_WAVE_CUH
#define ANDES_MULTI_WAVE_CUH

#include <andes/core/wave.cuh>

namespace andes {

/// A single phase: functor + selector
template<typename F, typename S>
struct wave_phase {
    F func;
    S selector;
    __host__ __device__ wave_phase(F f, S s) : func(f), selector(s) {}
};

/// Helper to construct a wave_phase
template<typename F, typename S>
__host__ __device__ wave_phase<F, S> make_wave_phase(F f, S s) { return {f, s}; }

/// Control block for multi-phase wave — stores phases to avoid passing by value
template<typename ArgPackType, size_t N, typename PhasesTupleType = void>
struct MultiWaveControlBlock {
    ArgPackType args;
    uint32_t blocks_done;

    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;
    PhasesTupleType phases;
};

/// Forward declaration of the phase kernel
template<size_t PhaseIdx, size_t NumPhases, typename PhasesTuple,
         typename ArgPackType, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void multi_wave_phase_kernel(
    MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>* ctrl,
    uint32_t n_tasks,
    uint32_t n_blocks_launched
);

/// Device helper to tail-launch the next phase (avoids circular __global__ reference)
template<size_t NextPhase, size_t NumPhases, typename PhasesTuple,
         typename ArgPackType, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void launch_phase(
    MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>* ctrl,
    uint32_t n_tasks
) {
    uint32_t tpb = ExecBlockSize;
    uint32_t n_blocks = (n_tasks + tpb - 1) / tpb;
    if (n_blocks > ctrl->max_blocks) n_blocks = ctrl->max_blocks;

    multi_wave_phase_kernel<NextPhase, NumPhases, PhasesTuple,
                            ArgPackType, ExecBlockSize,
                            TaskPathType, ExecutorType,
                            ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ExecBlockSize, ctrl->smem_bytes, cudaStreamTailLaunch>>>(
            ctrl, n_tasks, n_blocks);
}

/// Handle termination — create continuation or free
template<typename ArgPackType, size_t NumPhases, typename PhasesTuple,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void multi_wave_terminate(
    MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>* ctrl
) {
    if constexpr (!std::is_void_v<TaskPathType>) {
        auto* tp = reinterpret_cast<TaskPathType*>(ctrl->task_path);
        auto* exec = reinterpret_cast<ExecutorType*>(ctrl->executor);

        if constexpr (ContinuationIndex < TaskPathType::task_count) {
            auto* next = tp->template createNextTask<ContinuationIndex, InitialArgsTuple>(
                ctrl->args,
                reinterpret_cast<ReducerMetadataBase*>(ctrl->reducer_ptr),
                ctrl->future_ptr, ctrl->carry_ptr,
                reinterpret_cast<ReducerMetadataBase*>(ctrl->parent_reducer_ptr), true);
            if (next) exec->submit(next, 0);
        } else {
            if (ctrl->parent_reducer_ptr)
                atomicSub(&reinterpret_cast<ReducerMetadataBase*>(ctrl->parent_reducer_ptr)->pending_defers, 1);
        }
    }
    andes::global_free(ctrl);
}

/// The phase kernel — runs phase I's functor, then calls phase (I+1)'s selector
/// to determine phase (I+1)'s thread count.
///
/// Light selectors: run selector + tail-launch BEFORE the functor so the CDP2
/// runtime can prepare the next kernel while the current functor executes.
/// This is safe because light selectors only read args (not functor output).
///
/// Sync selectors: run after all blocks complete the functor (last-block pattern).
template<size_t PhaseIdx, size_t NumPhases, typename PhasesTuple,
         typename ArgPackType, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void multi_wave_phase_kernel(
    MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>* ctrl,
    uint32_t n_tasks,
    uint32_t n_blocks_launched
) {
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], ctrl->smem_bytes);

    auto& phase = ctrl->phases.template get<PhaseIdx>();

    constexpr size_t next_phase = (PhaseIdx + 1) % NumPhases;
    auto& next = ctrl->phases.template get<next_phase>();
    using NextSelectorType = decltype(next.selector);

    __threadfence();  // ensure previous phase's writes are visible

    // Early-launch: for light selectors, issue tail-launch before functor
    if constexpr (!is_wave_sync<NextSelectorType>::value) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            uint32_t next_n = ctrl->args.apply_mut(next.selector);
            if (next_n > 0) {
                launch_phase<next_phase, NumPhases, PhasesTuple, ArgPackType, ExecBlockSize,
                             TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                    ctrl, next_n);
            } else {
                multi_wave_terminate<ArgPackType, NumPhases, PhasesTuple, TaskPathType, ExecutorType,
                                     ContinuationIndex, InitialArgsTuple>(ctrl);
            }
        }
    }

    // Run this phase's functor with grid-stride loop
    WaveContext<1, ArgPackType> ctx{allocator, 0, 0, true};
    for (uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
         global_tid < n_tasks;
         global_tid += gridDim.x * (uint64_t)blockDim.x) {
        ctx.my_tid = global_tid;
        ctrl->args.apply_with_context(phase.func, ctx);
    }

    __threadfence();  // ensure this phase's writes are visible

    // Sync selectors: last block runs selector after all blocks complete
    if constexpr (is_wave_sync<NextSelectorType>::value) {
        __shared__ bool is_last;
        if (threadIdx.x == 0) {
            uint32_t finished = atomicAdd(&ctrl->blocks_done, 1) + 1;
            is_last = (finished == n_blocks_launched);
        }
        __syncthreads();
        if (is_last && threadIdx.x == 0) {
            ctrl->blocks_done = 0;
            auto& real_sel = next.selector.selector;
            uint32_t next_n = ctrl->args.apply_mut(real_sel);
            if (next_n > 0) {
                launch_phase<next_phase, NumPhases, PhasesTuple, ArgPackType, ExecBlockSize,
                             TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>(
                    ctrl, next_n);
            } else {
                multi_wave_terminate<ArgPackType, NumPhases, PhasesTuple, TaskPathType, ExecutorType,
                                     ContinuationIndex, InitialArgsTuple>(ctrl);
            }
        }
    }
}

/// Launch a multi-phase wave chain from device code
template<size_t ContinuationIndex, typename InitialArgsTuple,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         typename PhasesTuple, typename... Args>
__device__ void launch_multi_wave(
    PhasesTuple phases,
    TaskPathType* task_path,
    ExecutorType* executor,
    ArgPack<Args...> initial_args,
    ReducerMetadataBase* reducer_ptr,
    void* future_ptr, void* carry_ptr,
    ReducerMetadataBase* parent_reducer_ptr,
    uint32_t smem_bytes
) {
    using AP = ArgPack<Args...>;
    constexpr size_t N = PhasesTuple::size();
    using Ctrl = MultiWaveControlBlock<AP, N, PhasesTuple>;

    auto* ctrl = (Ctrl*)andes::global_malloc(sizeof(Ctrl));
    ctrl->args = initial_args;
    ctrl->blocks_done = 0;
    ctrl->task_path = task_path;
    ctrl->executor = executor;
    ctrl->reducer_ptr = reducer_ptr;
    ctrl->future_ptr = future_ptr;
    ctrl->carry_ptr = carry_ptr;
    ctrl->parent_reducer_ptr = parent_reducer_ptr;
    ctrl->smem_bytes = smem_bytes;
    ctrl->max_blocks = executor->max_blocks();
    ctrl->phases = phases;

    // Call phase 0's selector to get the initial thread count
    auto& phase0 = phases.template get<0>();
    auto& sel0 = unwrap_selector(phase0.selector);
    uint32_t n_tasks = ctrl->args.apply_mut(sel0);
    if (n_tasks == 0) {
        andes::global_free(ctrl);
        return;
    }

    uint32_t n_blocks = (n_tasks + ExecBlockSize - 1) / ExecBlockSize;
    if (n_blocks > ctrl->max_blocks) n_blocks = ctrl->max_blocks;

    multi_wave_phase_kernel<0, N, PhasesTuple, AP, ExecBlockSize,
                            TaskPathType, ExecutorType,
                            ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ExecBlockSize, smem_bytes, cudaStreamFireAndForget>>>(
            ctrl, n_tasks, n_blocks);
}

} // namespace andes

#endif // ANDES_MULTI_WAVE_CUH
