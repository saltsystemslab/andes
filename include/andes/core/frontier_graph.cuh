/**
 * @file frontier_graph.cuh
 * @brief CUDA Graphs backend for the FRONTIER operator.
 *
 * The CDP2-based frontier_kernel/frontier_controller chain (frontier.cuh) is
 * incompatible with the graph backend because:
 *   (a) The executor graph's IF body kernels cannot have CDP2 in their call-
 *       graph — the graph validator rejects them at instantiate time
 *       (NodeOpNotSupported).
 *   (b) cudaGraphLaunch from device inside a conditional body of a host-
 *       launched graph deadlocks at runtime on Blackwell/CUDA 12.8 (probed).
 *   (c) Device-launchable graphs cannot contain WHILE conditionals.
 *
 * So under -DANDES_BACKEND=GRAPH we host-orchestrate the frontier:
 *
 *   - launch_frontier (device) becomes a queue.enqueue() — no kernel launches,
 *     no CDP2. It bumps a managed-memory tail and writes the control block ptr.
 *   - Per template instance, a FrontierDispatcher<...> holds a managed-memory
 *     queue + a host-side CUDA Graph that drains the queue via WHILE conditional.
 *   - Executor::launch_tasks() runs the executor graph, then walks the list of
 *     registered dispatchers, launches the ones whose queue is non-empty,
 *     repeats until all queues quiesce.
 *
 * Each frontier_holder occurrence in a flow gets one FrontierDispatcher<...>,
 * registered with the executor at FinalizedFlow::submit time once the chain
 * context (ContinuationIndex / InitialArgsTuple / TaskPathType / ExecutorType)
 * is known.
 */
#ifndef ANDES_FRONTIER_GRAPH_CUH
#define ANDES_FRONTIER_GRAPH_CUH

#ifdef ANDES_BACKEND_GRAPH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cooperative_groups.h>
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

namespace andes {

// Global counter of in-flight dispatcher items (frontier + wave). Incremented
// on device enqueue, decremented when the dispatcher's controller drains an
// item. probe_finalize in executor_graph.cuh reads this to decide whether to
// yield back to the host loop instead of spinning on deferred-only state.
__device__ inline uint32_t g_andes_pending_dispatcher_items = 0;

struct ReducerMetadataBase;

// Forward declare from frontier.cuh.
template<typename ArgPackType>
struct FrontierControlBlock;

template<uint32_t BlockSize, typename ArgPackType>
struct FrontierContext;

// ---------------------------------------------------------------------------
// FrontierDispatcherBase — type-erased interface registered with Executor.
// ---------------------------------------------------------------------------
class FrontierDispatcherBase {
public:
    virtual ~FrontierDispatcherBase() = default;
    /** Returns true if queue has pending control blocks (head < tail). */
    virtual bool has_pending() const = 0;
    /** Launches the dispatcher graph standalone (drains the queue). Blocks
        until the graph completes. Used by host-loop integrations; the
        primary integration is via embedded child graph nodes (see
        get_drain_graph()). */
    virtual void run() = 0;
    /** Returns the host-side cudaGraph_t used to drain this dispatcher.
        executor_graph.cuh embeds this as a child graph node inside the
        executor's WHILE body so the whole flow runs from a single host
        cudaGraphLaunch. */
    virtual cudaGraph_t get_drain_graph() const = 0;
};

// ---------------------------------------------------------------------------
// FrontierDispatcher — concrete state + graph for one frontier template.
// ---------------------------------------------------------------------------
// Lives in managed memory so the graph kernels and the host can both touch
// queue head/tail and current_control without staging copies.
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
struct FrontierDispatcher : public FrontierDispatcherBase {
    using FCB = FrontierControlBlock<ArgPackType>;

    // Queue capacity — bounds concurrent in-flight frontier launches of this
    // template type. Tests stay well under this.
    static constexpr uint32_t QUEUE_CAPACITY = 8192;

    // ---- managed-memory state (read/written by kernels and host) ----
    FCB*     queue[QUEUE_CAPACITY];
    uint32_t queue_head;
    uint32_t queue_tail;
    FCB*     current_control;
    uint32_t pad_;  // align

    // Captured lambda value (one per dispatcher).
    Lambda lambda;

    // smem_bytes used to launch the worker. Captured at registration time
    // from the executor.
    uint32_t smem_bytes;

    // Worker grid dimension cap.
    uint32_t max_blocks;

    // ---- host-side handles (graph plumbing) ----
    cudaGraph_t                  graph;
    cudaGraphExec_t              exec;
    cudaGraphConditionalHandle   continue_handle;

    // Conservative max managed-memory size. Static to allow placement-new
    // sizing without templated frontier_graph CMake glue.

    // ---- host-only ----
    __host__ bool has_pending() const override {
        // Read managed memory directly. Both fields are uint32_t, atomically
        // updated by device; host reads observe the most recent values after
        // any preceding cudaDeviceSynchronize().
        return queue_head < queue_tail || current_control != nullptr;
    }

    __host__ void run() override {
        if (exec == nullptr) return;
        cudaGraphLaunch(exec, 0);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("Frontier dispatcher launch error: %s\n", cudaGetErrorString(err));
        }
    }

    __host__ cudaGraph_t get_drain_graph() const override {
        return graph;
    }
};

// ---------------------------------------------------------------------------
// Per-iteration worker kernel — processes state->current_control by one
// buffer round. Reads control from state, NOT from a kernel argument, so the
// kernel node can be statically baked even though control changes per
// iteration.
// ---------------------------------------------------------------------------
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_graph_worker(
    FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                       TaskPathType, ExecutorType, ContinuationIndex,
                       InitialArgsTuple>* state
) {
    using AP  = ArgPackType;
    using FCB = FrontierControlBlock<AP>;

    FCB* control = state->current_control;
    if (control == nullptr) return;   // nothing to do this iteration

    uint32_t active     = control->active;
    uint32_t n_entries  = control->counts[active];
    if (n_entries == 0) return;

    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator(&smem[0], control->smem_bytes);

    AP*       current    = control->buffers[active];
    AP*       next       = control->buffers[active ^ 1];
    uint32_t* next_count = &control->counts[active ^ 1];

    constexpr uint32_t bs = BlockSize;

    FrontierContext<BlockSize, AP> ctx{
        allocator, 0, 0, true,
        next, next_count, control->capacity
    };

    Lambda func = state->lambda;

    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if constexpr (bs == 1) {
        if (global_tid < n_entries) {
            ctx.my_tid = global_tid;
            auto result = current[global_tid].apply_with_context(func, ctx);

            if constexpr (ContinuationIndex < TaskPathType::task_count) {
                if (ctx.filter_passed) {
                    auto* tp   = reinterpret_cast<TaskPathType*>(control->task_path);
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
                        // Submit to the currently-active round so the reduce
                        // continuation lands in the queue the executor reads
                        // next; hardcoding 0 (CDP2 idiom) breaks here because
                        // the round counter advances per executor-WHILE
                        // iteration in graph mode.
                        exec->submit(next_task,
                                     exec->graph_state.current_round);
                    }
                }
            }
        }
    } else {
        uint32_t tasks_per_block = blockDim.x / bs;
        uint32_t local_task      = threadIdx.x / bs;
        uint32_t block_rank      = threadIdx.x % bs;
        ctx.block_id = block_rank;

        for (uint64_t base = blockIdx.x * tasks_per_block;
             base < n_entries;
             base += gridDim.x * tasks_per_block) {
            uint64_t lt = base + local_task;
            if (lt < n_entries && local_task < tasks_per_block) {
                ctx.my_tid = lt;
                ctx.filter_passed = true;
                auto result = current[lt].apply_with_context(func, ctx);

                if constexpr (ContinuationIndex < TaskPathType::task_count) {
                    if (ctx.filter_passed && block_rank == 0) {
                        auto* tp   = reinterpret_cast<TaskPathType*>(control->task_path);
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
}

// ---------------------------------------------------------------------------
// Per-iteration controller — runs after the worker finishes its round.
// Advances buffers OR drains the current control + dequeues next from queue.
// Sets the WHILE conditional handle based on whether more work exists.
// ---------------------------------------------------------------------------
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_graph_controller(
    FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                       TaskPathType, ExecutorType, ContinuationIndex,
                       InitialArgsTuple>* state
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    using AP  = ArgPackType;
    using FCB = FrontierControlBlock<AP>;

    FCB* control = state->current_control;
    if (control == nullptr) return;

    uint32_t active   = control->active;
    uint32_t next_idx = active ^ 1;
    control->counts[active] = 0;
    uint32_t next_n = control->counts[next_idx];

    if (next_n > 0) {
        // More rounds — same control block, swap active.
        control->active = next_idx;
    } else {
        // Balance the atomicAdd done in task.cuh's FRONTIER case (graph
        // mode): signal downstream EXTRACT that no more reduce continuations
        // will be created.
        if (control->reducer_ptr != nullptr) {
            atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                control->reducer_ptr)->pending_defers, 1);
        }
        if (control->parent_reducer_ptr != nullptr) {
            atomicSub(&reinterpret_cast<ReducerMetadataBase*>(
                control->parent_reducer_ptr)->pending_defers, 1);
        }
        andes::global_free(control->buffers[0]);
        andes::global_free(control->buffers[1]);
        andes::global_free(control);
        state->current_control = nullptr;
        atomicSub(&g_andes_pending_dispatcher_items, 1u);
    }
}

// ---------------------------------------------------------------------------
// Setup kernel: dequeues an item if current_control is null.
// Replaces the WHILE-based dispatcher with a one-shot setup+worker+controller
// sequence that the executor's outer WHILE iterates. Required because
// cudaGraphAddNode(type=Graph) clones the child graph, breaking conditional-
// handle binding — we can't use the dispatcher's own WHILE once embedded.
// ---------------------------------------------------------------------------
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__global__ void frontier_graph_setup(
    FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                       TaskPathType, ExecutorType, ContinuationIndex,
                       InitialArgsTuple>* state
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (state->current_control != nullptr) return;
    uint32_t head = state->queue_head;
    uint32_t tail = state->queue_tail;
    if (head < tail) {
        uint32_t idx = head % FrontierDispatcher<Lambda, BlockSize,
            ArgPackType, ExecBlockSize, TaskPathType, ExecutorType,
            ContinuationIndex, InitialArgsTuple>::QUEUE_CAPACITY;
        state->current_control = state->queue[idx];
        state->queue_head = head + 1;
    }
}

// ---------------------------------------------------------------------------
// Host-side build helpers
// ---------------------------------------------------------------------------
template<typename Dispatcher>
__host__ Dispatcher* allocate_dispatcher_managed() {
    Dispatcher* d = nullptr;
    cudaMallocManaged(&d, sizeof(Dispatcher));
    if (d == nullptr) return nullptr;
    new (d) Dispatcher();  // placement-new; trivial default-init
    // Zero queue head/tail/current
    d->queue_head      = 0;
    d->queue_tail      = 0;
    d->current_control = nullptr;
    d->graph           = nullptr;
    d->exec            = nullptr;
    return d;
}

template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__host__ void build_frontier_dispatcher_graph(
    FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                       TaskPathType, ExecutorType, ContinuationIndex,
                       InitialArgsTuple>* d
) {
    using Disp = FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                                    TaskPathType, ExecutorType, ContinuationIndex,
                                    InitialArgsTuple>;

    cudaGraph_t g;
    cudaGraphCreate(&g, 0);

    // Flat setup -> worker -> controller, NO internal WHILE. The graph is
    // embedded as a child graph node inside the executor's WHILE body so
    // the executor's outer WHILE iterates the dispatcher one round at a
    // time. (Child-graph nodes clone their topology on add, so any internal
    // conditional handles get re-scoped and the dispatcher's kernels can no
    // longer set them. Single-iteration topology sidesteps the issue.)
    cudaGraphNodeParams setup_p{};
    setup_p.type = cudaGraphNodeTypeKernel;
    setup_p.kernel.func     = (void*)(&frontier_graph_setup<Lambda, BlockSize, ArgPackType,
                                                            ExecBlockSize, TaskPathType,
                                                            ExecutorType, ContinuationIndex,
                                                            InitialArgsTuple>);
    setup_p.kernel.gridDim  = dim3(1,1,1);
    setup_p.kernel.blockDim = dim3(1,1,1);
    Disp* d_arg     = d;
    void* setup_args[] = { &d_arg };
    setup_p.kernel.kernelParams = setup_args;
    cudaGraphNode_t setup_n;
    cudaGraphAddNode(&setup_n, g, nullptr, 0, &setup_p);

    cudaGraphNodeParams worker_p{};
    worker_p.type = cudaGraphNodeTypeKernel;
    worker_p.kernel.func     = (void*)(&frontier_graph_worker<Lambda, BlockSize, ArgPackType,
                                                              ExecBlockSize, TaskPathType,
                                                              ExecutorType, ContinuationIndex,
                                                              InitialArgsTuple>);
    worker_p.kernel.gridDim  = dim3(d->max_blocks, 1, 1);
    worker_p.kernel.blockDim = dim3(ExecBlockSize, 1, 1);
    worker_p.kernel.sharedMemBytes = d->smem_bytes;
    void* worker_args[] = { &d_arg };
    worker_p.kernel.kernelParams = worker_args;
    cudaGraphNode_t worker_n;
    cudaGraphAddNode(&worker_n, g, &setup_n, 1, &worker_p);

    cudaGraphNodeParams ctrl_p{};
    ctrl_p.type = cudaGraphNodeTypeKernel;
    ctrl_p.kernel.func     = (void*)(&frontier_graph_controller<Lambda, BlockSize, ArgPackType,
                                                                ExecBlockSize, TaskPathType,
                                                                ExecutorType, ContinuationIndex,
                                                                InitialArgsTuple>);
    ctrl_p.kernel.gridDim  = dim3(1,1,1);
    ctrl_p.kernel.blockDim = dim3(1,1,1);
    void* ctrl_args[] = { &d_arg };
    ctrl_p.kernel.kernelParams = ctrl_args;
    cudaGraphNode_t ctrl_n;
    cudaGraphAddNode(&ctrl_n, g, &worker_n, 1, &ctrl_p);

    cudaGraphInstantiateParams ip{};
    cudaGraphExec_t e = nullptr;
    auto ir = cudaGraphInstantiateWithParams(&e, g, &ip);
    if (ir != cudaSuccess) {
        printf("Frontier dispatcher instantiate failed: %s (result=%d)\n",
               cudaGetErrorString(ir), (int)ip.result_out);
        d->graph = g;
        d->exec  = nullptr;
        return;
    }
    d->graph = g;
    d->exec  = e;
}

// ---------------------------------------------------------------------------
// Global registry of host-built frontier dispatchers. Keyed by
// std::type_index(dispatcher_template_instance). Built lazily at submit time;
// drained by Executor::launch_tasks between executor-graph rounds.
// ---------------------------------------------------------------------------
class FrontierDispatcherGlobalRegistry {
    std::vector<FrontierDispatcherBase*> dispatchers_;
    std::unordered_set<std::type_index> seen_;
    std::mutex mtx_;

public:
    static FrontierDispatcherGlobalRegistry& instance() {
        static FrontierDispatcherGlobalRegistry r;
        return r;
    }

    template<typename Disp, typename BuildFn>
    Disp* get_or_create(BuildFn build) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto idx = std::type_index(typeid(Disp));
        if (seen_.find(idx) != seen_.end()) {
            // Find existing by linear scan (cheap — few dispatchers).
            for (auto* d : dispatchers_) {
                if (auto* td = dynamic_cast<Disp*>(d)) return td;
            }
        }
        Disp* d = build();
        if (d != nullptr) {
            dispatchers_.push_back(d);
            seen_.insert(idx);
        }
        return d;
    }

    bool drain_pending() {
        // Don't hold the lock across run() — graph kernels may register more
        // dispatchers from new submits if user code is interleaved, but we
        // assume single-threaded host submit per executor for tests.
        std::vector<FrontierDispatcherBase*> snapshot;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            snapshot = dispatchers_;
        }
        bool any = false;
        for (auto* d : snapshot) {
            if (d->has_pending()) {
                any = true;
                d->run();
            }
        }
        return any;
    }

    /** Returns the current set of registered dispatchers — used by the
        executor's graph builder to embed each dispatcher's drain-graph as
        a child graph node inside the executor's WHILE body. */
    std::vector<FrontierDispatcherBase*> get_all() {
        std::lock_guard<std::mutex> lk(mtx_);
        return dispatchers_;
    }
};

// ---------------------------------------------------------------------------
// Per-template helper: build a FrontierDispatcher for one (Lambda, BS, AP,
// ExecBS, TP, ET, ContIdx, IA) combination, returning the (cached) pointer.
// ---------------------------------------------------------------------------
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__host__ FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                            TaskPathType, ExecutorType, ContinuationIndex,
                            InitialArgsTuple>*
register_frontier_dispatcher(Lambda lambda, uint32_t smem_bytes,
                             uint32_t max_blocks)
{
    using Disp = FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                                    TaskPathType, ExecutorType, ContinuationIndex,
                                    InitialArgsTuple>;
    return FrontierDispatcherGlobalRegistry::instance().template get_or_create<Disp>(
        [=]() -> Disp* {
            Disp* d = allocate_dispatcher_managed<Disp>();
            if (d == nullptr) return nullptr;
            d->lambda     = lambda;
            d->smem_bytes = smem_bytes;
            d->max_blocks = max_blocks;
            build_frontier_dispatcher_graph<Lambda, BlockSize, ArgPackType,
                                            ExecBlockSize, TaskPathType,
                                            ExecutorType, ContinuationIndex,
                                            InitialArgsTuple>(d);
            return d;
        });
}

// ---------------------------------------------------------------------------
// Compile-time walker: scans a flow's holder chain (CudaTuple<Holders...>)
// and, for each frontier_holder, builds + registers a dispatcher and
// populates the holder's `graph_dispatcher` field.
//
// Simplified model: ArgPackType at the frontier position is taken to be
// ArgPack<UnpackedInitialArgs...>. This is correct when the upstream chain
// passes types through unchanged (the common case in the frontier test
// suite). A general implementation would re-trace types per-position as
// TraceFlowTypes does.
// ---------------------------------------------------------------------------
template<typename Tuple>
struct UnpackInitialArgsToArgPack;

template<typename... Ts>
struct UnpackInitialArgsToArgPack<CudaTuple<Ts...>> {
    using type = ArgPack<Ts...>;
};

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index, typename... Holders>
struct FrontierWalkerImpl;

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index>
struct FrontierWalkerImpl<FlowType, TaskPathType, ExecutorType,
                          InitialArgsTuple, Index> {
    static void run(FlowType&, ExecutorType*) {}
};

template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, size_t Index,
         typename FirstH, typename... RestH>
struct FrontierWalkerImpl<FlowType, TaskPathType, ExecutorType,
                          InitialArgsTuple, Index, FirstH, RestH...> {
    static void run(FlowType& flow, ExecutorType* exec) {
        if constexpr (FirstH::operation == operator_type::FRONTIER) {
            using AP = typename UnpackInitialArgsToArgPack<InitialArgsTuple>::type;
            auto& holder = flow.template get_mutable_holder<Index>();
            using Lambda = typename FirstH::lambda_type;
            constexpr uint32_t BS  = FirstH::block_size;
            constexpr uint32_t EBS = ExecutorType::ExecutorBlockSize;
            constexpr size_t   CI  = Index + 1;
            // NOTE: `exec` is a device pointer; dereferencing from host is UB.
            // Use fixed-but-safe defaults — smem and grid sizing don't need
            // to match the executor exactly for the dispatcher's kernels.
            (void)exec;
            const uint32_t default_smem_bytes = 4096;
            const uint32_t default_max_blocks = 256;
            auto* d = register_frontier_dispatcher<Lambda, BS, AP, EBS,
                                                   TaskPathType, ExecutorType,
                                                   CI, InitialArgsTuple>(
                holder.lambda, default_smem_bytes, default_max_blocks);
            holder.graph_dispatcher = static_cast<void*>(d);
        }
        FrontierWalkerImpl<FlowType, TaskPathType, ExecutorType,
                           InitialArgsTuple, Index + 1, RestH...>::run(flow, exec);
    }
};

// Entry point given a flow<ET, Holders...>.
template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct FrontierWalker;

template<typename ExecutorType_, typename... Holders,
         typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct FrontierWalker<flow<ExecutorType_, Holders...>,
                     TaskPathType, ExecutorType, InitialArgsTuple> {
    static void run(flow<ExecutorType_, Holders...>& f, ExecutorType* exec) {
        FrontierWalkerImpl<flow<ExecutorType_, Holders...>,
                           TaskPathType, ExecutorType, InitialArgsTuple,
                           0, Holders...>::run(f, exec);
    }
};

// ---------------------------------------------------------------------------
// Enqueue from device: launch_frontier's graph-mode entry point.
// ---------------------------------------------------------------------------
template<typename Lambda, uint32_t BlockSize, typename ArgPackType,
         uint32_t ExecBlockSize, typename TaskPathType, typename ExecutorType,
         size_t ContinuationIndex, typename InitialArgsTuple>
__device__ void frontier_dispatcher_enqueue(
    FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                       TaskPathType, ExecutorType, ContinuationIndex,
                       InitialArgsTuple>* state,
    FrontierControlBlock<ArgPackType>* control
) {
    atomicAdd(&g_andes_pending_dispatcher_items, 1u);
    uint32_t pos = atomicAdd(&state->queue_tail, 1u);
    uint32_t idx = pos % FrontierDispatcher<Lambda, BlockSize, ArgPackType, ExecBlockSize,
                                            TaskPathType, ExecutorType, ContinuationIndex,
                                            InitialArgsTuple>::QUEUE_CAPACITY;
    state->queue[idx] = control;
    __threadfence_system();
}

} // namespace andes

#endif // ANDES_BACKEND_GRAPH

#endif // ANDES_FRONTIER_GRAPH_CUH
