/**
 * @file multi_wave.cuh
 * @brief Multi-phase mega-kernel wave for pipeline patterns
 *
 * All phases run in a single kernel with sense-reversing atomic grid barriers
 * between them. Grid is capped at 2× num_SMs for safe spin-wait. Each phase
 * uses grid-stride loops. Selectors run on block 0 thread 0 between barriers.
 *
 * When the last phase's selector returns >0, the kernel tail-launches itself
 * for the next iteration. When it returns 0, the chain terminates.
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

template<typename F, typename S>
__host__ __device__ wave_phase<F, S> make_wave_phase(F f, S s) { return {f, s}; }

/// Control block stored in global memory
template<typename ArgPackType, size_t N, typename PhasesTupleType = void>
struct MultiWaveControlBlock {
    ArgPackType args;
    PhasesTupleType phases;

    void* task_path;
    void* executor;
    void* reducer_ptr;
    void* future_ptr;
    void* carry_ptr;
    void* parent_reducer_ptr;
    uint32_t smem_bytes;
    uint32_t max_blocks;

    // Barrier state: [0]=count, [1]=sense
    unsigned int barrier[2];
    // Task count for current phase, written by selector, read by all blocks
    uint32_t n_tasks;
    // Termination flag
    uint32_t done;
};

// ============================================================================
// Sense-reversing grid barrier
// ============================================================================
template<typename Ctrl>
__device__ void mw_grid_barrier(Ctrl* ctrl) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int sense = atomicAdd(&ctrl->barrier[1], 0);  // read current sense
        unsigned int arrived = atomicAdd(&ctrl->barrier[0], 1) + 1;
        if (arrived == gridDim.x) {
            ctrl->barrier[0] = 0;
            __threadfence();
            atomicExch(&ctrl->barrier[1], 1 - sense);  // flip sense atomically
        } else {
            while (atomicAdd(&ctrl->barrier[1], 0) == sense) {}
        }
    }
    __syncthreads();
}

// ============================================================================
// Recursive phase runner: runs phase I, barrier, selector, then phase I+1
// Uses if constexpr to terminate at the last phase.
// ============================================================================
template<size_t I, size_t N>
struct RunPhases {
    template<typename Ctrl, typename ArgPackType>
    __device__ static void run(Ctrl* ctrl) {
        auto& phase = ctrl->phases.template get<I>();

        // Run functor with grid-stride loop
        WaveContext<1, ArgPackType> ctx{
            smem_allocator(nullptr, 0), 0, 0, true};
        uint32_t nt = ctrl->n_tasks;
        if (blockIdx.x == 0 && threadIdx.x == 0 && I < 6)
            printf("Phase %d: n_tasks=%u done=%u\n", (int)I, nt, ctrl->done);
        for (uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
             tid < nt;
             tid += gridDim.x * (uint64_t)blockDim.x) {
            ctx.my_tid = tid;
            ctrl->args.apply_with_context(phase.func, ctx);
        }

        // Barrier — all blocks must finish this phase
        mw_grid_barrier(ctrl);

        if constexpr (I + 1 < N) {
            // Selector for next phase
            auto& next_phase = ctrl->phases.template get<I + 1>();
            auto& sel = unwrap_selector(next_phase.selector);

            if (blockIdx.x == 0 && threadIdx.x == 0) {
                uint32_t next_n = ctrl->args.apply_mut(sel);
                ctrl->n_tasks = next_n;
                if (next_n == 0) ctrl->done = 1;
                __threadfence();
            }

            mw_grid_barrier(ctrl);
            if (ctrl->done) return;

            // Recurse to next phase
            RunPhases<I + 1, N>::template run<Ctrl, ArgPackType>(ctrl);
        } else {
            // Last phase done — selector for phase 0 (wrap-around) runs in mega_kernel
        }
    }
};

// ============================================================================
// The mega-kernel: runs all phases, then tail-launches itself if not done
// ============================================================================
template<size_t NumPhases, typename PhasesTuple,
         typename ArgPackType, uint32_t ExecBlockSize,
         typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void multi_wave_mega_kernel(
    MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>* ctrl
) {
    using Ctrl = MultiWaveControlBlock<ArgPackType, NumPhases, PhasesTuple>;

    // Reset state for this iteration
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctrl->done = 0;
        printf("MEGA-KERNEL ENTRY: n_tasks=%u gridDim=%u\n", ctrl->n_tasks, gridDim.x);
    }
    __syncthreads();

    // Run all N phases with barriers between them
    RunPhases<0, NumPhases>::template run<Ctrl, ArgPackType>(ctrl);

    // If terminated mid-chain, exit
    if (ctrl->done) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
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
        return;
    }

    // Last phase completed — run phase 0's selector for wrap-around
    auto& phase0 = ctrl->phases.template get<0>();
    auto& sel0 = unwrap_selector(phase0.selector);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t next_n = ctrl->args.apply_mut(sel0);
        ctrl->n_tasks = next_n;
        if (next_n == 0) ctrl->done = 1;
        __threadfence();
    }

    mw_grid_barrier(ctrl);

    if (ctrl->done) {
        // Terminate: create continuation or free
        if (blockIdx.x == 0 && threadIdx.x == 0) {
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
    } else {
        // Tail-launch self for next iteration
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            multi_wave_mega_kernel<NumPhases, PhasesTuple, ArgPackType, ExecBlockSize,
                                   TaskPathType, ExecutorType, ContinuationIndex, InitialArgsTuple>
                <<<gridDim.x, ExecBlockSize, ctrl->smem_bytes, cudaStreamTailLaunch>>>(ctrl);
        }
    }
}

// ============================================================================
// Launch entry point (called from device code by the executor)
// ============================================================================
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
    ctrl->phases = phases;
    ctrl->task_path = task_path;
    ctrl->executor = executor;
    ctrl->reducer_ptr = reducer_ptr;
    ctrl->future_ptr = future_ptr;
    ctrl->carry_ptr = carry_ptr;
    ctrl->parent_reducer_ptr = parent_reducer_ptr;
    ctrl->smem_bytes = smem_bytes;
    ctrl->max_blocks = executor->max_blocks();
    ctrl->barrier[0] = 0;
    ctrl->barrier[1] = 0;
    ctrl->done = 0;

    // Call phase 0's selector for initial task count
    auto& phase0 = phases.template get<0>();
    auto& sel0 = unwrap_selector(phase0.selector);
    uint32_t n_tasks = ctrl->args.apply_mut(sel0);
    if (n_tasks == 0) {
        andes::global_free(ctrl);
        return;
    }
    ctrl->n_tasks = n_tasks;
    __threadfence();

    // Cap grid at 2× max_blocks (which is num_SMs from executor)
    uint32_t n_blocks = ctrl->max_blocks * 2;

    multi_wave_mega_kernel<N, PhasesTuple, AP, ExecBlockSize,
                           TaskPathType, ExecutorType,
                           ContinuationIndex, InitialArgsTuple>
        <<<n_blocks, ExecBlockSize, smem_bytes, cudaStreamFireAndForget>>>(ctrl);
}

} // namespace andes

#endif // ANDES_MULTI_WAVE_CUH
