/**
 * @file wave_graph.cuh
 * @brief CUDA Graphs backend for the WAVE operator.
 *
 * Mirrors frontier_graph.cuh for the wave operator: launch_wave on device
 * becomes an enqueue, host-side WaveDispatcher graphs (WHILE conditional)
 * drain the queue between executor-graph rounds. Graph sequencing of worker
 * -> controller gives sync-selector semantics for free (no separate sync
 * kernel needed).
 */
#ifndef ANDES_WAVE_GRAPH_CUH
#define ANDES_WAVE_GRAPH_CUH

#ifdef ANDES_BACKEND_GRAPH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <vector>
#include <mutex>
#include <unordered_set>
#include <typeindex>

#include <andes/utils/arg_pack.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/flow.cuh>
#include <andes/core/frontier_graph.cuh>  // FrontierDispatcherBase (reused base)

namespace andes {

struct ReducerMetadataBase;

template<typename ArgPackType>
struct WaveControlBlock;

template<uint32_t BlockSize, typename ArgPackType>
struct WaveContext;

template<typename T> struct is_wave_sync;
template<typename T> struct is_wave_static;
template<typename S> __host__ __device__ auto& unwrap_selector(S& s);

template<typename T> struct ArgPackToDeviceFuture;

// Re-use FrontierDispatcherBase — it's just a tiny vtable.
using WaveDispatcherBase = FrontierDispatcherBase;

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
struct WaveDispatcher : public WaveDispatcherBase {
    using WCB = WaveControlBlock<ArgPackType>;

    static constexpr uint32_t QUEUE_CAPACITY = 8192;

    WCB*     queue[QUEUE_CAPACITY];
    uint32_t queue_head;
    uint32_t queue_tail;
    WCB*     current_control;
    uint32_t pad_;

    Lambda   lambda;
    Selector selector;
    uint32_t smem_bytes;
    uint32_t max_blocks;

    cudaGraph_t                  graph;
    cudaGraphExec_t              exec;
    cudaGraphConditionalHandle   continue_handle;

    __host__ bool has_pending() const override {
        return queue_head < queue_tail || current_control != nullptr;
    }

    __host__ void run() override {
        if (exec == nullptr) return;
        cudaGraphLaunch(exec, 0);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("Wave dispatcher launch error: %s\n", cudaGetErrorString(err));
        }
    }
};

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_graph_worker(
    WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                   TaskPathType, ExecutorType, ContinuationIndex,
                   InitialArgsTuple>* state
) {
    using AP  = ArgPackType;
    using WCB = WaveControlBlock<AP>;

    WCB* control = state->current_control;
    if (control == nullptr) return;
    uint32_t n_logical_tasks = control->n_threads;
    if (n_logical_tasks == 0) return;

    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    constexpr uint32_t bs = BlockSize;
    uint32_t tasks_per_block = blockDim.x / bs;
    if (tasks_per_block == 0) tasks_per_block = 1;
    uint32_t local_task = threadIdx.x / bs;
    uint32_t block_rank = threadIdx.x % bs;

    WaveContext<BlockSize, AP> ctx{allocator, 0, block_rank, true};

    Lambda func = state->lambda;

    for (uint64_t base = blockIdx.x * (uint64_t)tasks_per_block;
         base < n_logical_tasks;
         base += (uint64_t)gridDim.x * tasks_per_block) {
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
}

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_graph_controller(
    WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                   TaskPathType, ExecutorType, ContinuationIndex,
                   InitialArgsTuple>* state,
    cudaGraphConditionalHandle handle
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    using AP  = ArgPackType;
    using WCB = WaveControlBlock<AP>;

    WCB* control = state->current_control;
    if (control != nullptr) {
        Selector selector = state->selector;
        auto& real_sel = unwrap_selector(selector);
        uint32_t next_n = control->args.apply_mut(real_sel);

        if (next_n > 0) {
            control->n_threads = next_n;
        } else {
            // Terminate this wave: continuation + cleanup.
            auto* tp   = reinterpret_cast<TaskPathType*>(control->task_path);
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
                if (next != nullptr) exec->submit(next, 0);
            } else {
                if (control->future_ptr != nullptr) {
                    using FutureT = typename ArgPackToDeviceFuture<AP>::type;
                    auto* future = reinterpret_cast<FutureT*>(control->future_ptr);
                    future->set(argpack_to_tuple(control->args));
                }
                if (control->parent_reducer_ptr != nullptr) {
                    atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                        control->parent_reducer_ptr)->pending_defers, 1);
                }
            }

            andes::global_free(control);
            state->current_control = nullptr;
            atomicSub(&g_andes_pending_dispatcher_items, 1u);
        }
    }

    if (state->current_control == nullptr) {
        uint32_t head = state->queue_head;
        uint32_t tail = state->queue_tail;
        if (head < tail) {
            uint32_t idx = head % WaveDispatcher<Lambda, Selector, BlockSize,
                ArgPackType, ExecBlockSize, TaskPathType, ExecutorType,
                ContinuationIndex, InitialArgsTuple>::QUEUE_CAPACITY;
            state->current_control = state->queue[idx];
            state->queue_head = head + 1;
        }
    }

    uint32_t cont = (state->current_control != nullptr) ? 1u : 0u;
    cudaGraphSetConditional(handle, cont);
}

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void wave_graph_setup(
    WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                   TaskPathType, ExecutorType, ContinuationIndex,
                   InitialArgsTuple>* state,
    cudaGraphConditionalHandle handle
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (state->current_control == nullptr) {
        uint32_t head = state->queue_head;
        uint32_t tail = state->queue_tail;
        if (head < tail) {
            uint32_t idx = head % WaveDispatcher<Lambda, Selector, BlockSize,
                ArgPackType, ExecBlockSize, TaskPathType, ExecutorType,
                ContinuationIndex, InitialArgsTuple>::QUEUE_CAPACITY;
            state->current_control = state->queue[idx];
            state->queue_head = head + 1;
        }
    }
    uint32_t cont = (state->current_control != nullptr) ? 1u : 0u;
    cudaGraphSetConditional(handle, cont);
}

template<typename Disp>
__host__ Disp* allocate_wave_dispatcher_managed() {
    Disp* d = nullptr;
    cudaMallocManaged(&d, sizeof(Disp));
    if (d == nullptr) return nullptr;
    new (d) Disp();
    d->queue_head      = 0;
    d->queue_tail      = 0;
    d->current_control = nullptr;
    d->graph           = nullptr;
    d->exec            = nullptr;
    return d;
}

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__host__ void build_wave_dispatcher_graph(
    WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                   TaskPathType, ExecutorType, ContinuationIndex,
                   InitialArgsTuple>* d
) {
    using Disp = WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                                TaskPathType, ExecutorType, ContinuationIndex,
                                InitialArgsTuple>;

    cudaGraph_t g;
    cudaGraphCreate(&g, 0);

    cudaGraphConditionalHandle h;
    cudaGraphConditionalHandleCreate(&h, g, 0u, cudaGraphCondAssignDefault);
    d->continue_handle = h;

    cudaGraphNodeParams setup_p{};
    setup_p.type = cudaGraphNodeTypeKernel;
    setup_p.kernel.func     = (void*)(&wave_graph_setup<Lambda, Selector, BlockSize, ArgPackType,
                                                       ExecBlockSize, TaskPathType, ExecutorType,
                                                       ContinuationIndex, InitialArgsTuple>);
    setup_p.kernel.gridDim  = dim3(1,1,1);
    setup_p.kernel.blockDim = dim3(1,1,1);
    Disp* d_arg     = d;
    cudaGraphConditionalHandle h_arg = h;
    void* setup_args[] = { &d_arg, &h_arg };
    setup_p.kernel.kernelParams = setup_args;
    cudaGraphNode_t setup_n;
    cudaGraphAddNode(&setup_n, g, nullptr, 0, &setup_p);

    cudaGraphNodeParams while_p{};
    while_p.type = cudaGraphNodeTypeConditional;
    while_p.conditional.handle = h;
    while_p.conditional.type   = cudaGraphCondTypeWhile;
    while_p.conditional.size   = 1;
    cudaGraphNode_t while_n;
    cudaGraphAddNode(&while_n, g, &setup_n, 1, &while_p);
    cudaGraph_t body = while_p.conditional.phGraph_out[0];

    cudaGraphNodeParams worker_p{};
    worker_p.type = cudaGraphNodeTypeKernel;
    worker_p.kernel.func     = (void*)(&wave_graph_worker<Lambda, Selector, BlockSize, ArgPackType,
                                                         ExecBlockSize, TaskPathType, ExecutorType,
                                                         ContinuationIndex, InitialArgsTuple>);
    worker_p.kernel.gridDim  = dim3(d->max_blocks, 1, 1);
    worker_p.kernel.blockDim = dim3(ExecBlockSize, 1, 1);
    worker_p.kernel.sharedMemBytes = d->smem_bytes;
    void* worker_args[] = { &d_arg };
    worker_p.kernel.kernelParams = worker_args;
    cudaGraphNode_t worker_n;
    cudaGraphAddNode(&worker_n, body, nullptr, 0, &worker_p);

    cudaGraphNodeParams ctrl_p{};
    ctrl_p.type = cudaGraphNodeTypeKernel;
    ctrl_p.kernel.func     = (void*)(&wave_graph_controller<Lambda, Selector, BlockSize, ArgPackType,
                                                            ExecBlockSize, TaskPathType, ExecutorType,
                                                            ContinuationIndex, InitialArgsTuple>);
    ctrl_p.kernel.gridDim  = dim3(1,1,1);
    ctrl_p.kernel.blockDim = dim3(1,1,1);
    void* ctrl_args[] = { &d_arg, &h_arg };
    ctrl_p.kernel.kernelParams = ctrl_args;
    cudaGraphNode_t ctrl_n;
    cudaGraphAddNode(&ctrl_n, body, &worker_n, 1, &ctrl_p);

    cudaGraphInstantiateParams ip{};
    cudaGraphExec_t e = nullptr;
    auto ir = cudaGraphInstantiateWithParams(&e, g, &ip);
    if (ir != cudaSuccess) {
        printf("Wave dispatcher instantiate failed: %s (result=%d)\n",
               cudaGetErrorString(ir), (int)ip.result_out);
        d->graph = g;
        d->exec  = nullptr;
        return;
    }
    d->graph = g;
    d->exec  = e;
}

template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__host__ WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                        TaskPathType, ExecutorType, ContinuationIndex,
                        InitialArgsTuple>*
register_wave_dispatcher(Lambda lambda, Selector selector,
                         uint32_t smem_bytes, uint32_t max_blocks)
{
    using Disp = WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                                TaskPathType, ExecutorType, ContinuationIndex,
                                InitialArgsTuple>;
    return FrontierDispatcherGlobalRegistry::instance().template get_or_create<Disp>(
        [=]() -> Disp* {
            Disp* d = allocate_wave_dispatcher_managed<Disp>();
            if (d == nullptr) return nullptr;
            d->lambda     = lambda;
            d->selector   = selector;
            d->smem_bytes = smem_bytes;
            d->max_blocks = max_blocks;
            build_wave_dispatcher_graph<Lambda, Selector, BlockSize, ArgPackType,
                                        ExecBlockSize, TaskPathType, ExecutorType,
                                        ContinuationIndex, InitialArgsTuple>(d);
            return d;
        });
}

// ---------------------------------------------------------------------------
// Walker: registers a WaveDispatcher for each wave_holder in a flow chain.
// Mirrors FrontierWalker.
// ---------------------------------------------------------------------------
template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index, typename... Holders>
struct WaveWalkerImpl;

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index>
struct WaveWalkerImpl<FlowType, TaskPathType, ExecutorType,
                      InitialArgsTuple, Index> {
    static void run(FlowType&, ExecutorType*) {}
};

// Helper: get inner holder list from a flow<E, H...>.
template<typename F>
struct InnerHolders;

template<typename E, typename... H>
struct InnerHolders<flow<E, H...>> {
    template<template<typename, typename, typename, typename, size_t, typename...> class W,
             typename SubTaskPathType, typename SubExec, typename IA>
    static void run(flow<E, H...>& f, SubExec* exec) {
        W<flow<E, H...>, SubTaskPathType, SubExec, IA, 0, H...>::run(f, exec);
    }
};

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index,
         typename FirstH, typename... RestH>
struct WaveWalkerImpl<FlowType, TaskPathType, ExecutorType,
                      InitialArgsTuple, Index, FirstH, RestH...> {
    static void run(FlowType& flow, ExecutorType* exec) {
        if constexpr (FirstH::operation == operator_type::WAVE) {
            using AP = typename UnpackInitialArgsToArgPack<InitialArgsTuple>::type;
            auto& holder = flow.template get_mutable_holder<Index>();
            using Lambda   = typename FirstH::lambda_type;
            using Selector = std::decay_t<decltype(holder.selector)>;
            constexpr uint32_t BS  = FirstH::block_size;
            constexpr uint32_t EBS = ExecutorType::ExecutorBlockSize;
            constexpr size_t   CI  = Index + 1;
            (void)exec;
            const uint32_t default_smem_bytes = 4096;
            const uint32_t default_max_blocks = 256;
            auto* d = register_wave_dispatcher<Lambda, Selector, BS, AP, EBS,
                                               TaskPathType, ExecutorType,
                                               CI, InitialArgsTuple>(
                holder.lambda, holder.selector,
                default_smem_bytes, default_max_blocks);
            holder.graph_dispatcher = static_cast<void*>(d);
        } else if constexpr (FirstH::operation == operator_type::SUBFLOW ||
                             FirstH::operation == operator_type::WHILE_BODY) {
            // Recurse into the subflow's holders so wave-inside-subflow
            // dispatchers get registered too. SubTaskPath = TaskPath<SubFlow,Exec>.
            auto& holder = flow.template get_mutable_holder<Index>();
            using SubFlowType = typename FirstH::SubFlowType_t;
            using SubTaskPathType = TaskPath<SubFlowType, ExecutorType>;
            InnerHolders<SubFlowType>::template run<WaveWalkerImpl,
                                                    SubTaskPathType,
                                                    ExecutorType,
                                                    InitialArgsTuple>(
                holder.subflow, exec);
        }
        WaveWalkerImpl<FlowType, TaskPathType, ExecutorType,
                       InitialArgsTuple, Index + 1, RestH...>::run(flow, exec);
    }
};

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct WaveWalker;

template<typename ExecutorType_, typename... Holders,
         typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct WaveWalker<flow<ExecutorType_, Holders...>,
                  TaskPathType, ExecutorType, InitialArgsTuple> {
    static void run(flow<ExecutorType_, Holders...>& f, ExecutorType* exec) {
        WaveWalkerImpl<flow<ExecutorType_, Holders...>,
                       TaskPathType, ExecutorType, InitialArgsTuple,
                       0, Holders...>::run(f, exec);
    }
};

// ---------------------------------------------------------------------------
// Device-side enqueue: launch_wave's graph-mode entry point.
// ---------------------------------------------------------------------------
template<typename Lambda, typename Selector, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void wave_dispatcher_enqueue(
    WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                   TaskPathType, ExecutorType, ContinuationIndex,
                   InitialArgsTuple>* state,
    WaveControlBlock<ArgPackType>* control
) {
    atomicAdd(&g_andes_pending_dispatcher_items, 1u);
    uint32_t pos = atomicAdd(&state->queue_tail, 1u);
    uint32_t idx = pos % WaveDispatcher<Lambda, Selector, BlockSize, ArgPackType, ExecBlockSize,
                                        TaskPathType, ExecutorType, ContinuationIndex,
                                        InitialArgsTuple>::QUEUE_CAPACITY;
    state->queue[idx] = control;
    __threadfence_system();
}

} // namespace andes

#endif // ANDES_BACKEND_GRAPH

#endif // ANDES_WAVE_GRAPH_CUH
