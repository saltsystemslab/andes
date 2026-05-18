/**
 * @file executor_graph.cuh
 * @brief CUDA Graphs backend for Executor dispatch.
 *
 * Replaces the CDP2 `executor_main_kernel` round chain with a pre-instantiated
 * CUDA Graph. Selected only when -DANDES_BACKEND=GRAPH. CDP2 path remains in
 * task_executor.cuh for benchmarking.
 *
 * Graph shape:
 *
 *   probe_init  (sets round_continue from initial queue state)
 *   WHILE(round_continue):
 *     probe_setup        // reads queue counts, sets all IF handles +
 *                        // calls cudaGraphKernelNodeSetGridDim per node
 *     for q in [0..n_queues):
 *       IF(dispatch_multi[q]):  graph_process_tasks(exec, q)
 *       IF(dispatch_single[q]): graph_process_single_task(exec, q)
 *       IF(dispatch_custom[q]): graph_launch_custom(exec, q)   (CDP2, Phase 1)
 *       IF(cleanup[q]):         graph_clean_tasks(exec, q)
 *     IF(free_drain):
 *       graph_drain_free(exec) -> graph_swap_free(exec)
 *     IF(holder_drain):
 *       graph_drain_holder(exec) -> graph_swap_holder(exec)
 *     probe_finalize     // recompute round_continue
 *
 * Wrapper kernels take (Executor*, uint32_t queue_id) only — all dynamic state
 * (round, n_tasks, threads_per_task, task pointer, ...) is read from
 * exec->graph_state.qargs[queue_id], which the probe rewrites each iteration.
 * That means only gridDim needs the device-side update call.
 *
 * Requires CUDA 12.4+ (12.8 in our build matrix). Device-side API used:
 *   - cudaGraphSetConditional(handle, value)
 *   - cudaGraphKernelNodeSetGridDim(devnode, dim3)
 *
 * Host-side API used:
 *   - cudaGraphCreate, cudaGraphAddNode (type Kernel and Conditional)
 *   - cudaGraphConditionalHandleCreate
 *   - cudaGraphKernelNodeSetAttribute (DeviceUpdatableKernelNode)
 *   - cudaGraphInstantiate, cudaGraphLaunch, cudaGraphExecDestroy
 */

#ifndef ANDES_EXECUTOR_GRAPH_CUH
#define ANDES_EXECUTOR_GRAPH_CUH

#ifdef ANDES_BACKEND_GRAPH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <unordered_map>
#include <vector>
#include <cstddef>
#include <stdio.h>

#include <andes/core/task_base.cuh>
#include <andes/core/frontier_graph.cuh>  // for g_andes_pending_dispatcher_items
#include <andes/utils/andes_assert.cuh>
#include <gpu_error/thread_selectors.cuh>

#ifndef ANDES_ONE_TASK_KERNEL
#define ANDES_ONE_TASK_KERNEL 1
#endif

namespace andes {

// ---------------------------------------------------------------------------
// Per-queue / drain runtime arg storage. Lives in device memory; pointers to
// individual fields can be baked into kernel-node args at graph build time,
// but in this design the wrapper kernels just dereference qargs[queue_id]
// directly (queue_id is an immutable kernel arg, exec is the same).
// ---------------------------------------------------------------------------
struct GraphPerQueueArgs {
    uint32_t              round;
    uint64_t              n_tasks;
    uint64_t              queue_threads_per_task;

    // Single-task fast path
    GpuTaskBase*          task;
    uint32_t              bs;
    uint64_t              n_logical_tasks;
    uint32_t              n_blocks_launched;

    // Cleanup
    uint64_t              n_clean_blocks;
    uint64_t              n_clean_tasks;
};

struct GraphDrainArgs {
    uint32_t round;
    uint64_t n_tasks;
    uint64_t n_blocks;          // active_queue_n_blocks
    uint32_t active_queue_id;   // captured at probe time, used by swap kernel
};

// ---------------------------------------------------------------------------
// Executor-resident graph state.
// ---------------------------------------------------------------------------
struct ExecutorGraphState {
    cudaGraphConditionalHandle  round_continue_h;
    cudaGraphConditionalHandle  free_drain_h;
    cudaGraphConditionalHandle  holder_drain_h;
    cudaGraphConditionalHandle* dispatch_multi_h;   // [n_queues]
    cudaGraphConditionalHandle* dispatch_single_h;  // [n_queues]
    cudaGraphConditionalHandle* dispatch_custom_h;  // [n_queues]
    cudaGraphConditionalHandle* cleanup_h;          // [n_queues]

    cudaGraphDeviceNode_t* dispatch_multi_node;   // [n_queues]
    cudaGraphDeviceNode_t* dispatch_single_node;  // [n_queues]
    cudaGraphDeviceNode_t* dispatch_custom_node;  // [n_queues]
    cudaGraphDeviceNode_t* cleanup_node;          // [n_queues]
    cudaGraphDeviceNode_t  free_drain_node;
    cudaGraphDeviceNode_t  free_swap_node;
    cudaGraphDeviceNode_t  holder_drain_node;
    cudaGraphDeviceNode_t  holder_swap_node;

    GraphPerQueueArgs* qargs;        // [n_queues]
    GraphDrainArgs*    free_args;    // single
    GraphDrainArgs*    holder_args;  // single

    uint32_t current_round;

    // In-flight frontier/wave dispatcher items for THIS executor. Atomically
    // incremented by frontier_dispatcher_enqueue / wave_dispatcher_enqueue and
    // decremented when the dispatcher's controller drains an item; read by
    // graph_probe_setup (gates holder drain) and graph_probe_finalize (gates
    // WHILE termination). Per-executor — moved off the process-global counter
    // it used to share with other Executor instances in the same process.
    uint32_t pending_dispatcher_items;
};

// ---------------------------------------------------------------------------
// Host-side per-executor state (graph + graph_exec); registry keyed by the
// device executor pointer.
// ---------------------------------------------------------------------------
struct GraphBackendHostState {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    uint32_t n_queues = 0;
    // Set to FrontierDispatcherGlobalRegistry::current_generation() at build
    // time. Executor::launch_tasks rebuilds the executor graph whenever the
    // registry's generation advances — i.e., when a flow submitted between
    // launch_tasks() calls registered new FRONTIER / WAVE dispatchers that
    // the previously-built graph wouldn't have embedded.
    uint64_t built_generation = (uint64_t)-1;
};

inline std::unordered_map<void*, GraphBackendHostState>& graph_host_registry() {
    static std::unordered_map<void*, GraphBackendHostState> m;
    return m;
}

// ---------------------------------------------------------------------------
// Anonymous namespace: unique kernel symbols per TU (mirrors the CDP2 path's
// rationale in task_executor.cuh — compute-sanitizer otherwise complains
// about duplicate entry kernels when multiple TUs include this header).
// ---------------------------------------------------------------------------
namespace {

// --------- Wrapper kernels: (Executor*, queue_id) -> read qargs ------------

template <typename Executor>
__global__ void graph_process_tasks(Executor* exec, uint32_t queue_id) {
    extern __shared__ uint32_t smem[];
    auto& a = exec->graph_state.qargs[queue_id];

    auto allocator = exec->init_allocator(&smem[0], exec->smem_bytes);
    __threadfence();

    uint64_t tid = gpu_error::get_tid();
    uint64_t task_id = tid / a.queue_threads_per_task;
    if (task_id >= a.n_tasks) return;

    andes_assert(task_id < a.n_tasks, "Task ID overflow\n");

    auto task = exec->get_task(a.round, queue_id, task_id);
    andes_assert(task != nullptr, "Bad task in graph_process_tasks\n");

    uint64_t internal_tid = tid % a.queue_threads_per_task;
    uint32_t bs = task->block_size;
    uint64_t total_threads_needed = (uint64_t)task->n_threads_in_task * bs;
    if (internal_tid >= total_threads_needed) return;

    uint64_t logical_tid = (bs == 1) ? internal_tid : internal_tid / bs;
    uint64_t block_id    = (bs == 1) ? 0            : internal_tid % bs;

    task->run(allocator, a.round, logical_tid, block_id);
    __threadfence();
}

template <typename Executor>
__global__ void graph_process_single_task(Executor* exec, uint32_t queue_id) {
    extern __shared__ uint32_t smem[];
    auto& a = exec->graph_state.qargs[queue_id];

    auto allocator = exec->init_allocator(&smem[0], exec->smem_bytes);

    uint32_t bs = a.bs;
    uint32_t tasks_per_block = blockDim.x / bs;
    uint32_t local_task = threadIdx.x / bs;
    uint32_t block_rank = threadIdx.x % bs;
    auto run_fn = a.task->run_direct;

    for (uint64_t base = blockIdx.x * tasks_per_block; base < a.n_logical_tasks; base += gridDim.x * tasks_per_block) {
        uint64_t lt = base + local_task;
        if (lt < a.n_logical_tasks && threadIdx.x < tasks_per_block * bs) {
            run_fn(a.task, allocator, a.round, lt, block_rank);
        }
        __syncthreads();
        if (threadIdx.x == 0) allocator.reset();
        __syncthreads();
    }
}

template <typename Executor>
__global__ void graph_launch_custom(Executor* exec, uint32_t queue_id) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto& a = exec->graph_state.qargs[queue_id];
    auto task = exec->get_task(a.round, queue_id, 0);
    if (task == nullptr || task->run_direct == nullptr) return;

    uint64_t n_logical = task->n_threads_in_task;
    uint32_t bs = task->block_size;
    uint32_t tasks_per_cuda_block = Executor::ExecutorBlockSize / (bs == 0 ? 1u : bs);
    if (tasks_per_cuda_block == 0) tasks_per_cuda_block = 1;
    uint64_t total_blocks = (n_logical + tasks_per_cuda_block - 1) / tasks_per_cuda_block;

    task->launch_custom_kernel((void*)exec, a.round, n_logical,
                               (uint32_t)total_blocks, exec->smem_bytes);
}

template <typename Executor>
__global__ void graph_clean_tasks(Executor* exec, uint32_t queue_id) {
    __threadfence();
    auto& a = exec->graph_state.qargs[queue_id];

    uint64_t block_id = blockIdx.x;
    if (block_id >= a.n_clean_blocks) return;

    uint32_t local_tid = threadIdx.x;
    uint32_t slots_per_block = exec->slots_per_block();
    for (uint32_t i = local_tid; i < slots_per_block; i += blockDim.x) {
        uint64_t task_id = block_id * slots_per_block + i;
        if (task_id < a.n_clean_tasks) {
            auto task = exec->get_reset_task(a.round, queue_id, task_id);
            andes_assert(task != nullptr, "Bad task in graph_clean_tasks\n");
            andes::global_free(task);
        }
    }

    __syncthreads();
    if (local_tid == 0) {
        exec->queue_reset_block(a.round, queue_id, block_id);
    }
    __threadfence();
}

template <typename Executor>
__global__ void graph_drain_free(Executor* exec) {
    __threadfence();
    auto& a = *exec->graph_state.free_args;
    uint64_t tid = gpu_error::get_tid();
    if (tid >= a.n_tasks) return;

    void* allocation = (void*)exec->free_queue.read_active_task_by_task_id(tid);
    andes::global_free(allocation);
}

template <typename Executor>
__global__ void graph_swap_free(Executor* exec) {
    __threadfence();
    auto& a = *exec->graph_state.free_args;
    uint64_t tid = gpu_error::get_tid();
    if (tid >= a.n_blocks) return;
    if (tid == 0) {
        exec->free_queue.switch_active_queue();
        exec->free_queue.reset_queue(a.active_queue_id);
    }
    exec->free_queue.reset_queue_block(a.active_queue_id, tid);
    __threadfence();
}

template <typename Executor>
__global__ void graph_drain_holder(Executor* exec) {
    __threadfence();
    auto& a = *exec->graph_state.holder_args;
    uint64_t tid = gpu_error::get_tid();
    if (tid >= a.n_tasks) return;

    auto task = exec->holder_queue.read_active_task_by_task_id(tid);
    if (task->ready()) {
        exec->submit(task, a.round);
        exec->holder_queue.set_tasks_enqueued();
    } else {
        exec->holder_queue.enqueue_to_passive_queue(task);
    }
}

template <typename Executor>
__global__ void graph_swap_holder(Executor* exec) {
    __threadfence();
    auto& a = *exec->graph_state.holder_args;
    uint64_t tid = gpu_error::get_tid();
    if (tid >= a.n_blocks) return;
    if (tid == 0) {
        andes_assert(exec->holder_queue.assert_tasks_drained(), "Holder queue swap before drain\n");
        exec->holder_queue.switch_active_queue();
        exec->holder_queue.reset_queue(a.active_queue_id);
    }
    exec->holder_queue.reset_queue_block(a.active_queue_id, tid);
    __threadfence();
}

// --------- Probe kernels: set handles + update grid dims -------------------

template <typename Executor>
__global__ void graph_probe_setup(Executor* exec) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto& g = exec->graph_state;
    uint32_t round = g.current_round;
    uint32_t exec_block_size = Executor::ExecutorBlockSize;
    uint32_t max_blocks = exec->max_blocks();
    uint32_t n_queues = exec->n_queues;

#ifdef ANDES_GRAPH_DEBUG
    printf("[probe_setup round=%u] n_queues=%u\n", round, n_queues);
#endif

    // Track whether ANY queue has live tasks this round. We mirror CDP2's
    // `live_kernel_launches==0` gate on the holder drain so we don't ever
    // drain when the executor still has work in the main queues (CDP2's
    // assert_tasks_drained invariant only holds under that gate).
    //
    // Pending frontier/wave dispatcher items also count as "live": their
    // resolution will (a) submit reduce/continuation tasks to the main
    // queues and/or (b) flip futures that gate currently-deferred tasks.
    // If we drain the holder queue before the dispatchers run, deferred
    // tasks waiting on those futures are guaranteed to re-defer and the
    // graph_swap_holder assertion fires under ANDES_DEBUG.
    bool any_live_this_round = (g.pending_dispatcher_items != 0);

    for (uint32_t q = 0; q < n_queues; ++q) {
        uint64_t n_tasks = exec->get_n_live_tasks(round, q);
        if (n_tasks != 0) any_live_this_round = true;
        uint64_t threads_per_task = 1ULL << q;

#ifdef ANDES_GRAPH_DEBUG
        uint64_t n_clean_dbg = exec->get_n_clean_tasks(round, q);
        if (n_tasks || n_clean_dbg) {
            printf("  q=%u: n_live=%llu n_clean=%llu tpt=%llu\n",
                   q, (unsigned long long)n_tasks, (unsigned long long)n_clean_dbg,
                   (unsigned long long)threads_per_task);
        }
#endif

        bool do_multi = false, do_single = false, do_custom = false;
        if (n_tasks == 1 && threads_per_task > exec_block_size && ANDES_ONE_TASK_KERNEL) {
            auto task = exec->get_task(round, q, 0);
            if (task->run_direct != nullptr) {
                // Phase 1: route fast_reduce tasks through the regular single-
                // task path instead of CDP2 launch_custom_kernel. CDP2 fire-
                // and-forget from a graph node doesn't block the next graph
                // node, so the custom path races against cleanup/dispatch.
                // Phase 2 will make typed reduce/run kernels first-class
                // graph nodes.
                do_single = true;
            } else {
                do_multi = true;
            }
        } else if (n_tasks != 0) {
            do_multi = true;
        }

        cudaGraphSetConditional(g.dispatch_multi_h[q],  do_multi  ? 1u : 0u);
        cudaGraphSetConditional(g.dispatch_single_h[q], do_single ? 1u : 0u);
        cudaGraphSetConditional(g.dispatch_custom_h[q], do_custom ? 1u : 0u);

        auto& a = g.qargs[q];
        a.round = round;
        a.queue_threads_per_task = threads_per_task;
        a.n_tasks = n_tasks;

        if (do_multi) {
            uint64_t n_threads = n_tasks * threads_per_task;
            uint64_t n_blocks = (n_threads - 1ULL) / exec_block_size + 1;
            cudaGraphKernelNodeSetGridDim(g.dispatch_multi_node[q],
                                          dim3((uint32_t)n_blocks, 1, 1));
        }
        if (do_single) {
            auto task = exec->get_task(round, q, 0);
            a.task = task;
            a.bs = task->block_size;
            a.n_logical_tasks = task->n_threads_in_task;
            uint32_t tpb = exec_block_size / (a.bs == 0 ? 1u : a.bs);
            if (tpb == 0) tpb = 1;
            uint64_t total = (a.n_logical_tasks + tpb - 1) / tpb;
            uint64_t n_blocks = total < max_blocks ? total : max_blocks;
            a.n_blocks_launched = (uint32_t)n_blocks;
            cudaGraphKernelNodeSetGridDim(g.dispatch_single_node[q],
                                          dim3((uint32_t)n_blocks, 1, 1));
        }
        if (do_custom) {
            cudaGraphKernelNodeSetGridDim(g.dispatch_custom_node[q],
                                          dim3(1, 1, 1));
        }

        // MUST use reset_queue (atomic count read + zero), not just get_n_clean_tasks.
        // CDP2's executor_main_kernel does this in the parent — without the reset,
        // n_tasks stays >0 and later rounds re-clean already-freed tasks.
        uint64_t n_clean = exec->reset_queue(round, q);
        cudaGraphSetConditional(g.cleanup_h[q], n_clean > 0 ? 1u : 0u);
        if (n_clean > 0) {
            uint64_t n_blocks = (n_clean - 1) / exec->slots_per_block() + 1;
            a.n_clean_tasks = n_clean;
            a.n_clean_blocks = n_blocks;
            cudaGraphKernelNodeSetGridDim(g.cleanup_node[q],
                                          dim3((uint32_t)n_blocks, 1, 1));
        }
    }

    uint64_t free_n = exec->get_deferred_frees_count();
    cudaGraphSetConditional(g.free_drain_h, free_n > 0 ? 1u : 0u);
    if (free_n > 0) {
        uint64_t n_deferred_blocks = (free_n - 1) / exec->slots_per_block() + 1;
        g.free_args->round = round;
        g.free_args->n_tasks = free_n;
        g.free_args->n_blocks = n_deferred_blocks;
        g.free_args->active_queue_id = exec->free_queue.get_active_queue();

        uint64_t drain_grid = (free_n - 1) / exec_block_size + 1;
        uint64_t swap_grid  = (n_deferred_blocks - 1) / exec_block_size + 1;
        cudaGraphKernelNodeSetGridDim(g.free_drain_node, dim3((uint32_t)drain_grid, 1, 1));
        cudaGraphKernelNodeSetGridDim(g.free_swap_node,  dim3((uint32_t)swap_grid, 1, 1));
    }

    uint64_t holder_n = exec->get_deferred_tasks_count();
    // CDP2 only drains holder when no live work this round; mirror that or
    // we risk firing drain (and the swap that follows) when nothing in holder
    // can be re-submitted yet.
    bool drain_holder = (holder_n > 0) && !any_live_this_round;
    cudaGraphSetConditional(g.holder_drain_h, drain_holder ? 1u : 0u);
    if (drain_holder) {
        uint64_t n_deferred_blocks = (holder_n - 1) / exec->slots_per_block() + 1;
        g.holder_args->round = round;
        g.holder_args->n_tasks = holder_n;
        g.holder_args->n_blocks = n_deferred_blocks;
        g.holder_args->active_queue_id = exec->holder_queue.get_active_queue();

        uint64_t drain_grid = (holder_n - 1) / exec_block_size + 1;
        uint64_t swap_grid  = (n_deferred_blocks - 1) / exec_block_size + 1;
        cudaGraphKernelNodeSetGridDim(g.holder_drain_node, dim3((uint32_t)drain_grid, 1, 1));
        cudaGraphKernelNodeSetGridDim(g.holder_swap_node,  dim3((uint32_t)swap_grid, 1, 1));
    }

#ifdef ANDES_GRAPH_DEBUG
    printf("  free_n=%llu holder_n=%llu\n",
           (unsigned long long)exec->get_deferred_frees_count(),
           (unsigned long long)exec->get_deferred_tasks_count());
#endif

    // Advance current_round so the dispatch kernels see the round we just
    // computed args for (they read qargs[q].round), and probe_finalize reads
    // the NEXT round's queues.
    g.current_round = round + 1;
}

template <typename Executor>
__global__ void graph_probe_finalize(Executor* exec) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto& g = exec->graph_state;
    uint32_t next_round = g.current_round;  // already incremented by setup

    bool any_live = false;
    for (uint32_t q = 0; q < exec->n_queues; ++q) {
        if (exec->get_n_live_tasks(next_round, q) != 0) { any_live = true; break; }
    }
    // Mirror the CDP2 spin-until-empty style: keep the WHILE alive while
    // deferred tasks remain. Holder_drain re-enqueues resolved deferreds,
    // and dispatcher child graphs in the same WHILE body drain pending
    // frontier/wave items in-line (setting futures, decrementing reducer
    // pending_defers) — so what previously required a host loop now
    // resolves entirely on-device.
    if (!any_live) {
        if (exec->get_deferred_tasks_count() != 0) any_live = true;
        else if (g.pending_dispatcher_items != 0) any_live = true;
    }

#ifdef ANDES_GRAPH_DEBUG
    printf("[probe_finalize next_round=%u] any_live=%d\n", next_round, (int)any_live);
#endif

    cudaGraphSetConditional(g.round_continue_h, any_live ? 1u : 0u);
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Host-side graph builder. Constructs the WHILE-conditional graph, allocates
// device-side handle/devnode/arg arrays, instantiates the graph, registers
// (graph, graph_exec) in the host registry, and cudaMemcpys the populated
// graph_state into the device executor.
// ---------------------------------------------------------------------------
template <typename Executor>
class GraphBuilder {
public:
    __host__ static void build(Executor* device_executor_ptr);
    __host__ static void destroy(void* device_executor_ptr);

private:
    // Helper: add a Kernel node and capture its device-updateable handle.
    __host__ static cudaGraphNode_t add_dev_updateable_kernel(
        cudaGraph_t parent, cudaGraphNode_t* deps, size_t n_deps,
        void* func, dim3 grid, dim3 block, uint32_t smem, void** args,
        cudaGraphDeviceNode_t* out_devnode);
};

template <typename Executor>
__host__ inline cudaGraphNode_t GraphBuilder<Executor>::add_dev_updateable_kernel(
    cudaGraph_t parent, cudaGraphNode_t* deps, size_t n_deps,
    void* func, dim3 grid, dim3 block, uint32_t smem, void** args,
    cudaGraphDeviceNode_t* out_devnode)
{
    cudaGraphNodeParams p = {};
    p.type = cudaGraphNodeTypeKernel;
    p.kernel.func = func;
    p.kernel.gridDim = grid;
    p.kernel.blockDim = block;
    p.kernel.sharedMemBytes = smem;
    p.kernel.kernelParams = args;
    p.kernel.extra = nullptr;

    cudaGraphNode_t node;
    cudaError_t err = cudaGraphAddNode(&node, parent, deps, n_deps, &p);
    if (err != cudaSuccess) {
        fprintf(stderr, "executor_graph: cudaGraphAddNode(Kernel) failed: %s\n", cudaGetErrorString(err));
        *out_devnode = nullptr;
        return nullptr;
    }

    cudaLaunchAttributeValue attr = {};
    attr.deviceUpdatableKernelNode.deviceUpdatable = 1;
    err = cudaGraphKernelNodeSetAttribute(
        node, cudaLaunchAttributeDeviceUpdatableKernelNode, &attr);
    if (err != cudaSuccess) {
        fprintf(stderr, "executor_graph: SetAttribute(DeviceUpdatable) failed: %s\n", cudaGetErrorString(err));
    }
    *out_devnode = attr.deviceUpdatableKernelNode.devNode;
    return node;
}

template <typename Executor>
__host__ inline void GraphBuilder<Executor>::build(Executor* device_executor_ptr) {
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    uint32_t n_queues = 0;
    cudaMemcpy(&n_queues,
               (char*)device_executor_ptr + offsetof(Executor, n_queues),
               sizeof(uint32_t), cudaMemcpyDeviceToHost);

    ExecutorGraphState gs = {};
    cudaGraph_t graph;
    cudaError_t err = cudaGraphCreate(&graph, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "executor_graph: cudaGraphCreate failed: %s\n", cudaGetErrorString(err));
        return;
    }

    // Device-side arrays
    cudaMalloc(&gs.dispatch_multi_h,  sizeof(cudaGraphConditionalHandle) * n_queues);
    cudaMalloc(&gs.dispatch_single_h, sizeof(cudaGraphConditionalHandle) * n_queues);
    cudaMalloc(&gs.dispatch_custom_h, sizeof(cudaGraphConditionalHandle) * n_queues);
    cudaMalloc(&gs.cleanup_h,         sizeof(cudaGraphConditionalHandle) * n_queues);
    cudaMalloc(&gs.dispatch_multi_node,  sizeof(cudaGraphDeviceNode_t) * n_queues);
    cudaMalloc(&gs.dispatch_single_node, sizeof(cudaGraphDeviceNode_t) * n_queues);
    cudaMalloc(&gs.dispatch_custom_node, sizeof(cudaGraphDeviceNode_t) * n_queues);
    cudaMalloc(&gs.cleanup_node,         sizeof(cudaGraphDeviceNode_t) * n_queues);
    cudaMalloc(&gs.qargs,        sizeof(GraphPerQueueArgs) * n_queues);
    cudaMalloc(&gs.free_args,    sizeof(GraphDrainArgs));
    cudaMalloc(&gs.holder_args,  sizeof(GraphDrainArgs));
    cudaMemset(gs.qargs, 0, sizeof(GraphPerQueueArgs) * n_queues);
    cudaMemset(gs.free_args, 0, sizeof(GraphDrainArgs));
    cudaMemset(gs.holder_args, 0, sizeof(GraphDrainArgs));
    gs.current_round = 0;
    gs.pending_dispatcher_items = 0;

    std::vector<cudaGraphConditionalHandle> h_dispatch_multi(n_queues), h_dispatch_single(n_queues),
                                            h_dispatch_custom(n_queues, 0), h_cleanup(n_queues);

    cudaGraphConditionalHandleCreate(&gs.round_continue_h, graph, 1u, cudaGraphCondAssignDefault);
    cudaGraphConditionalHandleCreate(&gs.free_drain_h,     graph, 0u, cudaGraphCondAssignDefault);
    cudaGraphConditionalHandleCreate(&gs.holder_drain_h,   graph, 0u, cudaGraphCondAssignDefault);
    for (uint32_t q = 0; q < n_queues; ++q) {
        cudaGraphConditionalHandleCreate(&h_dispatch_multi[q],  graph, 0u, cudaGraphCondAssignDefault);
        cudaGraphConditionalHandleCreate(&h_dispatch_single[q], graph, 0u, cudaGraphCondAssignDefault);
        // Phase 1: dispatch_custom is unused — fast_reduce routes through
        // graph_process_single_task. Don't create the handle (CUDA rejects
        // unused conditional handles in cudaGraphInstantiate). Custom path
        // becomes a Phase 2 task once typed reduce kernels are folded into
        // the graph directly.
        cudaGraphConditionalHandleCreate(&h_cleanup[q],         graph, 0u, cudaGraphCondAssignDefault);
    }
    cudaMemcpy(gs.dispatch_multi_h,  h_dispatch_multi.data(),  sizeof(cudaGraphConditionalHandle) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.dispatch_single_h, h_dispatch_single.data(), sizeof(cudaGraphConditionalHandle) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.dispatch_custom_h, h_dispatch_custom.data(), sizeof(cudaGraphConditionalHandle) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.cleanup_h,         h_cleanup.data(),         sizeof(cudaGraphConditionalHandle) * n_queues, cudaMemcpyHostToDevice);

    // -- WHILE node containing the round body
    cudaGraphNodeParams while_params = {};
    while_params.type = cudaGraphNodeTypeConditional;
    while_params.conditional.handle = gs.round_continue_h;
    while_params.conditional.type   = cudaGraphCondTypeWhile;
    while_params.conditional.size   = 1;

    cudaGraphNode_t while_node;
    cudaGraphAddNode(&while_node, graph, nullptr, 0, &while_params);
    cudaGraph_t round_body = while_params.conditional.phGraph_out[0];

    // Host-side storage for the (Executor*, queue_id) kernel args. These are
    // BAKED into the kernel node at AddNode time (cudaGraphAddNode copies the
    // pointed-to values into the node's param area). The host-side variables
    // need only live until the AddNode call returns.
    Executor* host_exec_arg = device_executor_ptr;
    std::vector<uint32_t> queue_id_args(n_queues);
    for (uint32_t q = 0; q < n_queues; ++q) queue_id_args[q] = q;

    auto add_if_kernel = [&](cudaGraphConditionalHandle handle,
                             cudaGraphNode_t prev,
                             void* func,
                             uint32_t q,
                             cudaGraphDeviceNode_t* out_devnode,
                             dim3 block,
                             uint32_t smem)
                             -> cudaGraphNode_t
    {
        cudaGraphNodeParams ifp = {};
        ifp.type = cudaGraphNodeTypeConditional;
        ifp.conditional.handle = handle;
        ifp.conditional.type   = cudaGraphCondTypeIf;
        ifp.conditional.size   = 1;
        cudaGraphNode_t if_node;
        cudaGraphAddNode(&if_node, round_body, &prev, 1, &ifp);
        cudaGraph_t body = ifp.conditional.phGraph_out[0];

        void* args[] = { &host_exec_arg, &queue_id_args[q] };
        add_dev_updateable_kernel(body, nullptr, 0,
                                  func, dim3(1,1,1), block, smem, args, out_devnode);
        return if_node;
    };

    auto add_if_single_kernel = [&](cudaGraphConditionalHandle handle,
                                    cudaGraphNode_t prev,
                                    void* func,
                                    cudaGraphDeviceNode_t* out_devnode,
                                    dim3 block,
                                    uint32_t smem)
                                    -> cudaGraphNode_t
    {
        cudaGraphNodeParams ifp = {};
        ifp.type = cudaGraphNodeTypeConditional;
        ifp.conditional.handle = handle;
        ifp.conditional.type   = cudaGraphCondTypeIf;
        ifp.conditional.size   = 1;
        cudaGraphNode_t if_node;
        cudaGraphAddNode(&if_node, round_body, &prev, 1, &ifp);
        cudaGraph_t body = ifp.conditional.phGraph_out[0];

        void* args[] = { &host_exec_arg };
        add_dev_updateable_kernel(body, nullptr, 0,
                                  func, dim3(1,1,1), block, smem, args, out_devnode);
        return if_node;
    };

    // -- probe_setup head node
    cudaGraphNode_t probe_setup_n;
    {
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeKernel;
        p.kernel.func = (void*)graph_probe_setup<Executor>;
        p.kernel.gridDim = dim3(1, 1, 1);
        p.kernel.blockDim = dim3(1, 1, 1);
        p.kernel.sharedMemBytes = 0;
        void* args[] = { &host_exec_arg };
        p.kernel.kernelParams = args;
        cudaGraphAddNode(&probe_setup_n, round_body, nullptr, 0, &p);
    }

    // -- Per-queue IF chain
    cudaGraphNode_t prev = probe_setup_n;
    uint32_t exec_smem = 0;
    cudaMemcpy(&exec_smem,
               (char*)device_executor_ptr + offsetof(Executor, smem_bytes),
               sizeof(uint32_t), cudaMemcpyDeviceToHost);
    dim3 exec_block(Executor::ExecutorBlockSize, 1, 1);

    std::vector<cudaGraphDeviceNode_t> tmp_multi(n_queues), tmp_single(n_queues),
                                       tmp_custom(n_queues), tmp_cleanup(n_queues);
    for (uint32_t q = 0; q < n_queues; ++q) {
        prev = add_if_kernel(h_dispatch_multi[q],  prev,
                             (void*)graph_process_tasks<Executor>,
                             q, &tmp_multi[q], exec_block, exec_smem);
        prev = add_if_kernel(h_dispatch_single[q], prev,
                             (void*)graph_process_single_task<Executor>,
                             q, &tmp_single[q], exec_block, exec_smem);
        // Phase 1: dispatch_custom path is disabled (see handle creation
        // above). Phase 2 will fold typed reduce/run kernels into the graph.
        tmp_custom[q] = nullptr;
        prev = add_if_kernel(h_cleanup[q],         prev,
                             (void*)graph_clean_tasks<Executor>,
                             q, &tmp_cleanup[q], exec_block, 0);
    }
    cudaMemcpy(gs.dispatch_multi_node,  tmp_multi.data(),   sizeof(cudaGraphDeviceNode_t) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.dispatch_single_node, tmp_single.data(),  sizeof(cudaGraphDeviceNode_t) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.dispatch_custom_node, tmp_custom.data(),  sizeof(cudaGraphDeviceNode_t) * n_queues, cudaMemcpyHostToDevice);
    cudaMemcpy(gs.cleanup_node,         tmp_cleanup.data(), sizeof(cudaGraphDeviceNode_t) * n_queues, cudaMemcpyHostToDevice);

    // -- Free drain + swap (two kernels inside one IF body)
    {
        cudaGraphNodeParams ifp = {};
        ifp.type = cudaGraphNodeTypeConditional;
        ifp.conditional.handle = gs.free_drain_h;
        ifp.conditional.type   = cudaGraphCondTypeIf;
        ifp.conditional.size   = 1;
        cudaGraphNode_t if_node;
        cudaGraphAddNode(&if_node, round_body, &prev, 1, &ifp);
        cudaGraph_t body = ifp.conditional.phGraph_out[0];

        void* args[] = { &host_exec_arg };
        cudaGraphNode_t drain_n = add_dev_updateable_kernel(
            body, nullptr, 0, (void*)graph_drain_free<Executor>,
            dim3(1,1,1), exec_block, 0, args, &gs.free_drain_node);
        add_dev_updateable_kernel(
            body, &drain_n, 1, (void*)graph_swap_free<Executor>,
            dim3(1,1,1), exec_block, 0, args, &gs.free_swap_node);

        prev = if_node;
    }

    // -- Holder drain + swap
    {
        cudaGraphNodeParams ifp = {};
        ifp.type = cudaGraphNodeTypeConditional;
        ifp.conditional.handle = gs.holder_drain_h;
        ifp.conditional.type   = cudaGraphCondTypeIf;
        ifp.conditional.size   = 1;
        cudaGraphNode_t if_node;
        cudaGraphAddNode(&if_node, round_body, &prev, 1, &ifp);
        cudaGraph_t body = ifp.conditional.phGraph_out[0];

        void* args[] = { &host_exec_arg };
        cudaGraphNode_t drain_n = add_dev_updateable_kernel(
            body, nullptr, 0, (void*)graph_drain_holder<Executor>,
            dim3(1,1,1), exec_block, 0, args, &gs.holder_drain_node);
        add_dev_updateable_kernel(
            body, &drain_n, 1, (void*)graph_swap_holder<Executor>,
            dim3(1,1,1), exec_block, 0, args, &gs.holder_swap_node);

        prev = if_node;
    }

    // -- Embedded frontier/wave dispatcher child graphs (after holder drain;
    // see comment above). Each registered dispatcher's drain graph is added
    // as a child graph node so the whole executor/dispatcher loop runs in a
    // single host-launched graph. Dispatcher kernels are pure (no CDP2, no
    // device-side graph launches); their controllers atomically decrement
    // g_andes_pending_dispatcher_items so probe_finalize knows when to exit.
    // NB: Registry is read at graph-build time. GraphBuilder::build() runs
    // lazily on the first launch_tasks() after the walker has registered
    // dispatchers at submit() time, so single-flow-per-executor sees every
    // needed dispatcher here.
    {
        auto dispatchers =
            FrontierDispatcherGlobalRegistry::instance().get_all();
        for (auto* d : dispatchers) {
            cudaGraph_t child = d->get_drain_graph();
            if (child == nullptr) continue;
            cudaGraphNodeParams p = {};
            p.type = cudaGraphNodeTypeGraph;
            p.graph.graph = child;
            cudaGraphNode_t child_n;
            cudaGraphAddNode(&child_n, round_body, &prev, 1, &p);
            prev = child_n;
        }
    }

    // -- probe_finalize tail
    {
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeKernel;
        p.kernel.func = (void*)graph_probe_finalize<Executor>;
        p.kernel.gridDim = dim3(1, 1, 1);
        p.kernel.blockDim = dim3(1, 1, 1);
        p.kernel.sharedMemBytes = 0;
        void* args[] = { &host_exec_arg };
        p.kernel.kernelParams = args;
        cudaGraphNode_t fin_n;
        cudaGraphAddNode(&fin_n, round_body, &prev, 1, &p);
        (void)fin_n;
    }

    // -- Instantiate. Use WithParams so we get the specific failure reason
    // when the validator rejects a topology (e.g. a kernel whose body
    // contains a CDP2 launch hits NodeOpNotSupported on Blackwell). The
    // executor's launch_tasks falls back to CDP2 dispatch when instantiate
    // fails — that covers `frontier` until its internal CDP2 self-relaunch
    // is converted to a self-relaunching graph.
    cudaGraphExec_t exec_handle = nullptr;
    cudaGraphInstantiateParams inst_params = {};
    cudaError_t inst_err = cudaGraphInstantiateWithParams(&exec_handle, graph, &inst_params);
    if (inst_err != cudaSuccess) {
        const char* r = "unknown";
        switch (inst_params.result_out) {
            case cudaGraphInstantiateSuccess: r = "Success"; break;
            case cudaGraphInstantiateError: r = "Error"; break;
            case cudaGraphInstantiateInvalidStructure: r = "InvalidStructure"; break;
            case cudaGraphInstantiateNodeOperationNotSupported: r = "NodeOpNotSupported"; break;
            case cudaGraphInstantiateMultipleDevicesNotSupported: r = "MultiDeviceNotSupported"; break;
            case cudaGraphInstantiateConditionalHandleUnused: r = "ConditionalHandleUnused"; break;
            default: break;
        }
        fprintf(stderr, "executor_graph: cudaGraphInstantiate failed: %s (%s)\n",
                cudaGetErrorString(inst_err), r);
        exec_handle = nullptr;  // Force CDP2 fallback in launch_tasks.
    }

    GraphBackendHostState st;
    st.graph = graph;
    st.graph_exec = exec_handle;
    st.n_queues = n_queues;
    // Stamp the build with the registry's current generation so the next
    // launch_tasks() can detect dispatcher set changes (multi-flow submit
    // between launches) and rebuild the graph.
    st.built_generation =
        FrontierDispatcherGlobalRegistry::instance().current_generation();
    graph_host_registry()[(void*)device_executor_ptr] = st;

    // Copy populated graph_state into the device executor.
    cudaMemcpy((char*)device_executor_ptr + offsetof(Executor, graph_state),
               &gs, sizeof(ExecutorGraphState), cudaMemcpyHostToDevice);
}

template <typename Executor>
__host__ inline void GraphBuilder<Executor>::destroy(void* device_executor_ptr) {
    auto it = graph_host_registry().find(device_executor_ptr);
    if (it == graph_host_registry().end()) return;
    if (it->second.graph_exec) cudaGraphExecDestroy(it->second.graph_exec);
    if (it->second.graph)      cudaGraphDestroy(it->second.graph);
    graph_host_registry().erase(it);
}

template <typename Executor>
__host__ inline void graph_launch_tasks(void* device_executor_ptr) {
    auto& reg = graph_host_registry();
    auto it = reg.find(device_executor_ptr);
    if (it == reg.end() || it->second.graph_exec == nullptr) {
        fprintf(stderr, "executor_graph: graph not built for executor %p\n", device_executor_ptr);
        return;
    }
    cudaGraphLaunch(it->second.graph_exec, 0);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "executor_graph: launch error: %s\n", cudaGetErrorString(err));
    }
}

} // namespace andes

#endif // ANDES_BACKEND_GRAPH
#endif // ANDES_EXECUTOR_GRAPH_CUH
