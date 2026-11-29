// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_TASK_EXECUTOR
#define ANDES_TASK_EXECUTOR

#include <andes/utils/flow_profile.cuh>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <andes/core/task_base.cuh>
#include <andes/utils/pdl.cuh>
#include <andes/utils/lazy_seed.cuh>
#include <andes/core/task_queue.cuh>
#include <andes/core/multi_queue.cuh>
#include <andes/core/submission_handle.cuh>
#include <andes/utils/andes_assert.cuh>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/loads.cuh>
#include <gpu_error/helpers.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_stats.cuh>
#include <andes/utils/occupancy_report.cuh>
#include <andes/utils/flow_stats_registry.cuh>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/scoped_runtime.cuh>
#ifndef ANDES_FRONTIER_SPILL_HEAP_BYTES
#define ANDES_FRONTIER_SPILL_HEAP_BYTES (256ull << 20)   // see frontier.cuh (spill)
#endif
#include <andes/core/holder_queue.cuh>
#include <andes/utils/frontier_grow_warn.cuh>


// Default per-block dynamic shared memory the executor reserves for
// ctx.allocate(). Kept small: this smem is reserved for EVERY launch (including
// cooperative-block kernels that only use static __shared__ and never allocate),
// so an oversized default silently caps occupancy. Measured on the SSB star-scan
// (sm_120): 16KB -> 1.60x the raw kernel, 8KB -> 1.45x, 4KB -> 1.06x (parity).
// Flows that allocate more from ctx should raise it via Builder::smem_bytes().
#ifndef EXECUTOR_SMEM_SIZE_DEFAULT
#define EXECUTOR_SMEM_SIZE_DEFAULT 4096
#endif

#ifndef ANDES_ONE_TASK_KERNEL
#define ANDES_ONE_TASK_KERNEL 1
#endif

// Queues whose threads_per_task meets or exceeds this threshold get the
// CDP2 recursive dispatcher regardless of n_tasks.
#ifndef ANDES_LARGE_TASK_THRESHOLD
#define ANDES_LARGE_TASK_THRESHOLD (128ULL * 1024ULL * 1024ULL)
#endif

// Max task kernels launched per recursive dispatcher invocation.
// Keeps the CUDA hardware launch queue from overflowing.
#ifndef ANDES_LARGE_TASK_DISPATCH_BATCH
#define ANDES_LARGE_TASK_DISPATCH_BATCH 16
#endif

// ANDES_REDUCE_USE_TREE: default lives in core/task_base.cuh (it is tested by
// typed_reduce_kernel in core/task.cuh, which is preprocessed before this file).

// Persistent-grid block budget for big single-task / fast-reduce kernels:
// max_blocks() = num_sms * ANDES_REDUCE_BLOCKS_PER_SM. capped_blocks =
// min(total_blocks_needed, max_blocks()), so this only adds blocks for LARGE
// workloads (better memory-latency hiding) and is a no-op for small ones
// (already capped at total). 256 is the generic default: it gives ~33K blocks
// on a 132-SM H200, enough to hide neighbor-list pointer-chasing latency while
// grid-stride accumulation keeps the per-block reduction cheap. Tuned on orkut
// triangle-count (H200 ~99->92ms, d4067 ~93->84ms); the previous default of 32
// starved latency-bound reduces of resident warps.
#ifndef ANDES_REDUCE_BLOCKS_PER_SM
#define ANDES_REDUCE_BLOCKS_PER_SM 256
#endif

#ifdef ANDES_STATS
// stats fields are in the Executor class; ANDES_STATS_INC defined in andes_stats.cuh
#endif

namespace andes {



// Anonymous namespace: gives each TU a unique kernel symbol so
// compute-sanitizer doesn't flag "Duplicate entry kernels".
namespace {

// Kernel that runs tasks.
// Handles task execution.
template <typename Executor>
__global__ void process_tasks_kernel(Executor * executor, uint32_t round, uint32_t queue_id, uint64_t queue_threads_per_task, uint64_t n_tasks, uint32_t smem_bytes){
    ANDES_KOCC(8);
    ANDES_FPROF_SPAN(C_PROC);

    //printf("Entering task processor\n");

    extern __shared__ uint32_t smem[];

    auto allocator = executor->init_allocator(&smem[0], smem_bytes);

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    uint64_t task_id = tid/queue_threads_per_task;

    if (task_id >= n_tasks) return;

    andes_assert(tid < n_tasks * queue_threads_per_task,
                 "process_tasks_kernel: tid=", tid,
                 " exceeds n_tasks*queue_threads_per_task=", n_tasks * queue_threads_per_task,
                 " (round=", round, ", queue_id=", queue_id, ")\n");

    andes_assert(task_id < n_tasks,  "Task ID ", task_id, " more than ", n_tasks, "\n");

    auto task = executor->get_task(round, queue_id, task_id);

    andes_assert(task != nullptr, "Round ", round,
                                ": queue ", queue_id,
                                " has bad task ", task_id,
                                "/", n_tasks, "\n");

    uint64_t internal_tid = tid % queue_threads_per_task;

    // Compute thread mapping inline from GpuTaskBase members — avoids virtual dispatch
    uint32_t bs = task->block_size;
    uint64_t total_threads_needed = (uint64_t)task->n_threads_in_task * bs;

    andes_assert(total_threads_needed <= queue_threads_per_task, "Task needs ", total_threads_needed, " threads but queue has max ", queue_threads_per_task, "\n");

    if (internal_tid >= total_threads_needed) return;

    uint64_t logical_tid = (bs == 1) ? internal_tid : internal_tid / bs;
    uint64_t block_id = (bs == 1) ? 0 : internal_tid % bs;

    // printf("Kernel thread tid=%llu, internal_tid=%llu -> logical_tid=%llu, block_id=%llu\n",
    //        tid, internal_tid, logical_tid, block_id);

    { ANDES_FPROF_TT(TT_RUN); task->run(allocator, round, logical_tid, block_id); }
    
    // Don't free here - will be freed in cleanup phase
    
    //ensure children are synchronized.
    //__threadfence();
    __threadfence();

}

// Queue cleanup runs in TWO phases so its occupancy is independent of
// slots_per_block:
//
//   clean_tasks_kernel   (phase 1) — frees every task in a drained queue. Its
//        grid is sized off n_tasks (capped at max_blocks(), grid-strided),
//        exactly like process_tasks_kernel. The old design launched
//        n_tasks/slots_per_block blocks (one per pool-block), so a large
//        slots_per_block collapsed the grid — e.g. 6.3M tasks at 16384 slots
//        = 385 blocks on ~188 SMs — leaving the GPU badly under-occupied and
//        making cleanup the dominant per-round cost (~2x overall).
//   reset_blocks_kernel  (phase 2) — nulls each pool-block's block_base and
//        marks it UNALLOCATED; O(n_blocks) work. Tail-launched from phase 1 so
//        it runs only AFTER every free completes: reset_block() nulls
//        block_base[b], which get_reset_task()->read_task() reads to locate a
//        task, so all reads must finish first. The kernel boundary is the
//        device-wide barrier that ordering needs (a single kernel could only
//        __threadfence, which would race read-vs-null across blocks).
template <typename Executor>
__global__ void reset_blocks_kernel(Executor * executor, uint32_t round, uint32_t queue_id, uint64_t n_blocks){
    ANDES_FPROF_SPAN(C_RESET);

    __threadfence();

    for (uint64_t block_id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         block_id < n_blocks;
         block_id += (uint64_t)gridDim.x * blockDim.x){
        executor->queue_reset_block(round, queue_id, block_id);
    }

    __threadfence();

}

//clear tasks - memory needs to be wiped before next kernel reset.
template <typename Executor>
__global__ void clean_tasks_kernel(Executor * executor, uint32_t round, uint32_t queue_id, uint64_t n_blocks, uint64_t n_tasks){
    ANDES_FPROF_SPAN(C_CLEAN);

    __threadfence();

    // Phase 1: free every task, grid-strided over the flat task range so all
    // gridDim.x*blockDim.x threads participate regardless of slots_per_block.
    for (uint64_t task_id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         task_id < n_tasks;
         task_id += (uint64_t)gridDim.x * blockDim.x){

        auto task = executor->get_reset_task(round, queue_id, task_id);

        andes_assert(task != nullptr,
                     "clean_tasks_kernel: get_reset_task returned nullptr (round=", round,
                     ", queue_id=", queue_id, ", task_id=", task_id,
                     "/", n_tasks, "); queue likely corrupted\n");

        // Embedded tasks live inside a larger combined allocation (e.g.
        // Phase 3 AggNode block); the AggNode's free path reclaims the
        // whole block, so don't free the task pointer here.
        if (!task->is_embedded) andes::global_free(task);

    }

    __threadfence();

    // Phase 2: after this grid completes (all frees done + visible), reset the
    // per-block queue metadata. One thread tail-launches it so the launch waits
    // for the whole free grid before any block_base is nulled.
    if (blockIdx.x == 0 && threadIdx.x == 0){
        uint32_t max_b       = executor->max_blocks();
        uint64_t reset_grid  = (n_blocks + Executor::ExecutorBlockSize - 1) / Executor::ExecutorBlockSize;
        if (reset_grid > max_b) reset_grid = max_b;
        if (reset_grid == 0)    reset_grid = 1;
        reset_blocks_kernel<Executor><<<reset_grid, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, round, queue_id, n_blocks);
    }

    __threadfence();

}




// Walk the (post-swap, now-active) holder queue and cancel every task in it.
// Invoked from swap_and_drain_holder_queues when the previous drain pass
// made zero forward progress (no task was either submitted or cancelled) —
// that means every remaining task is stuck on a future no one will ever
// resolve, and we'd otherwise loop forever. Cancelling propagates skip
// through each task's chain (FlowTask::cancel_chain marks future_ptr skipped
// when end-of-chain and decrements parent_reducer) and frees the task.
template <typename Executor>
__global__ void close_holder_queue(Executor* executor, uint64_t n_tasks, uint64_t n_blocks, uint32_t round){
    ANDES_FPROF_SPAN(C_HDRAIN);
    __threadfence();
    uint64_t tid = gpu_error::get_tid();
    if (tid >= n_tasks) return;

    auto task = executor->holder_queue.read_active_task_by_task_id(tid);
    task->cancel_chain();
    if (!task->is_embedded) andes::global_free(task);

    if (tid == 0){
        uint32_t active = executor->holder_queue.get_active_queue();
        executor->holder_queue.reset_queue(active);
    }
    executor->holder_queue.reset_queue_block(executor->holder_queue.get_active_queue(), tid);
    __threadfence();
}


template <typename Executor>
__global__ void swap_and_drain_holder_queues(Executor * executor, uint64_t active_queue_n_blocks, uint32_t active_queue, uint32_t round){
    ANDES_FPROF_SPAN(C_HDRAIN);

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_blocks) return;

    bool made_progress = false;
    if (tid == 0){
        made_progress = executor->holder_queue.assert_tasks_drained();
        executor->holder_queue.switch_active_queue();
        // Reset the old active queue (now passive) task count
        executor->holder_queue.reset_queue(active_queue);
    }

    //holder queue does not free these tasks - eventually they move to the executor
    executor->holder_queue.reset_queue_block(active_queue, tid);

    __threadfence();

    if (tid == 0 && !made_progress){
        // No task became ready and none were cancelled either — every
        // remaining task is permanently blocked. Sweep the holder queue
        // (now the new active queue after swap) and cancel every task so
        // the executor can terminate. This is the holder-queue closing
        // pass; it replaces the old andes_assert that fired on stalls.
        uint32_t new_active = executor->holder_queue.get_active_queue();
        uint64_t n_remaining = executor->holder_queue.get_active_n_tasks();
        if (n_remaining > 0){
            uint64_t n_close_blocks = (n_remaining-1)/Executor::ExecutorBlockSize+1;
            close_holder_queue<Executor><<<n_close_blocks, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, n_remaining, n_close_blocks, round);
        }
    }
}


//signal a drain of the holder queue system.
// host cleanup calls this kernel.
//pull from active queue and either
// 1) reenqueue into executor (task is fully resolved),
// 2) cancel its chain (task is resolved but an upstream got skipped),
// 3) defer to the next iteration of the holder (still pending).
template <typename Executor>
__global__ void drain_holder_queue(Executor * executor, uint64_t active_queue_n_tasks, uint64_t active_queue_n_blocks, uint32_t round){
    ANDES_FPROF_SPAN(C_HDRAIN);

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_tasks) return;

    uint32_t active_queue = executor->holder_queue.get_active_queue();

    auto task = executor->holder_queue.read_active_task_by_task_id(tid);

    bool is_ready = task->ready();

    if (is_ready){
        // Resolved: real result available, or every input is was_skipped.
        // The latter means an upstream chain was cancelled — propagate skip
        // through this task's chain rather than running it.
        if (task->any_input_skipped()){
            task->cancel_chain();
            if (!task->is_embedded) andes::global_free(task);
        } else {
            executor->submit(task, round);
        }
        executor->holder_queue.set_tasks_enqueued();
    } else {
        executor->holder_queue.enqueue_to_passive_queue(task);
    }

    if (tid == 0) {
        swap_and_drain_holder_queues<Executor><<<(active_queue_n_blocks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, active_queue_n_blocks, active_queue, round);
    }

}


template <typename Executor>
__global__ void swap_and_drain_free_queues(Executor * executor, uint64_t active_queue_n_blocks, uint32_t active_queue, uint32_t round){
    ANDES_FPROF_SPAN(C_FDRAIN);

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_blocks) return;

    if (tid == 0){
        executor->free_queue.switch_active_queue();
        // Reset the old active queue (now passive) task count
        executor->free_queue.reset_queue(active_queue);
    }

    //holder queue does not free these tasks - eventually they move to the executor
    executor->free_queue.reset_queue_block(active_queue, tid);

    __threadfence();

}


// Process the free queue's active entries at round boundary.
//
// Entry encoding: each Task-slot holds (ptr | rounds_remaining), where
// rounds_remaining occupies the low 4 bits. Gallatin returns 16-byte
// aligned pointers so the low 4 bits of a real allocation pointer are
// always zero, leaving room for a 0..15 counter.
//
// Per-entry behaviour:
//   rounds_remaining == 0  -> free the underlying pointer.
//   rounds_remaining >  0  -> re-enqueue (ptr | rounds_remaining - 1) onto
//                             the passive queue, so the next round's
//                             swap promotes it back to active with one
//                             fewer round to live.
//
// This is the per-entry analogue of "in every iteration we swap queues but
// copy over objects that are not ready to be freed" — the per-entry
// counter generalises the existing "free at end of this round" semantics
// to "free at end of round + N" without requiring a separate task to be
// scheduled in some future round (which the executor can't currently do
// safely past R+1).
template <typename Executor>
__global__ void drain_free_queue(Executor * executor, uint64_t active_queue_n_tasks, uint64_t active_queue_n_blocks, uint32_t round){
    ANDES_FPROF_SPAN(C_FDRAIN);

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_tasks) return;

    uint32_t active_queue = executor->free_queue.get_active_queue();

    void * allocation = (void *) executor->free_queue.read_active_task_by_task_id(tid);
    uint32_t rounds_remaining = static_cast<uint32_t>(reinterpret_cast<uint64_t>(allocation) & 0xFULL);

    if (rounds_remaining == 0u) {
        andes::global_free(allocation);
    } else {
        // Counter-bearing entry: strip the counter and re-enqueue to
        // passive with one fewer round to live.
        uint64_t bare       = reinterpret_cast<uint64_t>(allocation) & ~0xFULL;
        uint64_t re_encoded = bare | static_cast<uint64_t>(rounds_remaining - 1u);
        executor->free_queue.enqueue_to_passive_queue(
            reinterpret_cast<typename Executor::TaskType>(re_encoded));
    }

    // NOTE: the swap (switch active↔passive, reset old active) is now
    // launched by the *parent* kernel (executor_main_kernel) in its own
    // tail stream, immediately after this drain — see the task_type==2
    // branch of executor_main_kernel. That keeps drain → swap →
    // exec_main(round+1) serialized in parent's tail stream FIFO; if we
    // tail-launched swap from inside drain (drain's own tail stream),
    // swap would race with the next exec_main(round+1) which lives in
    // parent's tail stream. That race was previously masked by an
    // incidental printf inside the parent's task_type==2 branch that
    // delayed drain's launch enough for swap to win the race; removing
    // the printf exposed it (ForEach24MVec → Billion crashed with an
    // illegal memory access in the second test's first launch_tasks).
}


// template <typename Executor, typename Task>
// __global__ void print_stats_kernel(){

// }



// Virtual-dispatch kernel for a single task at a specific task_id offset.
// Grid-stride kernel for the virtual-dispatch path through
// dispatch_large_tasks_kernel. Mirrors process_single_task_kernel's
// (tasks_per_block, local_task, block_rank) decomposition so that for
// block_size > 1, all `bs` threads of one logical task are co-located
// in a single CUDA block — preserving __syncthreads() / shared-memory
// semantics that intra-task code relies on. The caller caps the grid
// at max_blocks(); the outer grid-stride loop covers any logical-task
// remainder.
template <typename Executor>
__global__ void process_tasks_kernel_single(Executor* executor, uint32_t round, uint32_t queue_id,
                                             uint32_t smem_bytes, uint64_t task_id) {
    ANDES_FPROF_SPAN(C_PROC);
    extern __shared__ uint32_t smem[];
    auto allocator = executor->init_allocator(&smem[0], smem_bytes);
    __threadfence();

    auto task = executor->get_task(round, queue_id, task_id);
    andes_assert(task != nullptr, "Bad task in large task single dispatch\n");

    uint32_t bs = task->block_size;
    uint64_t n_logical_tasks = (uint64_t)task->n_threads_in_task;

    uint32_t tasks_per_block = blockDim.x / (bs > 0 ? bs : 1U);
    if (tasks_per_block == 0) tasks_per_block = 1;
    uint32_t local_task = threadIdx.x / (bs > 0 ? bs : 1U);
    uint32_t block_rank = threadIdx.x % (bs > 0 ? bs : 1U);

    for (uint64_t base = (uint64_t)blockIdx.x * tasks_per_block;
         base < n_logical_tasks;
         base += (uint64_t)gridDim.x * tasks_per_block) {

        uint64_t lt = base + local_task;
        if (lt < n_logical_tasks && threadIdx.x < tasks_per_block * bs) {
            ANDES_FPROF_TT(TT_RUN); task->run(allocator, round, lt, block_rank);
        }

        __syncthreads();
        if (threadIdx.x == 0) allocator.reset();
        __syncthreads();
    }

    __threadfence();
}


// Grid-stride kernel for single-task queues (fallback path).
// Task pointer passed directly to avoid queue re-derivation.
template <typename Executor>
__global__ void process_single_task_kernel(Executor * executor, GpuTaskBase* task, GpuTaskBase::run_fn_t run_fn, uint32_t round, uint64_t n_logical_tasks, uint32_t smem_bytes, uint32_t bs, uint32_t n_blocks_launched){
    ANDES_KOCC(9);
    ANDES_FPROF_SPAN(C_PROC);

    extern __shared__ uint32_t smem[];

    auto allocator = executor->init_allocator(&smem[0], smem_bytes);

    uint32_t tasks_per_block = blockDim.x / bs;
    uint32_t local_task = threadIdx.x / bs;
    uint32_t block_rank = threadIdx.x % bs;

    for (uint64_t base = blockIdx.x * tasks_per_block; base < n_logical_tasks; base += gridDim.x * tasks_per_block) {

        uint64_t lt = base + local_task;

        if (lt < n_logical_tasks && threadIdx.x < tasks_per_block * bs) {
            run_fn(task, allocator, round, lt, block_rank);
        }

        __syncthreads();

        if (threadIdx.x == 0) {
            allocator.reset();
        }

        __syncthreads();
    }
}


// CDP2 recursive dispatcher for large-task queues (threads_per_task >= ANDES_LARGE_TASK_THRESHOLD).
// Launches at most ANDES_LARGE_TASK_DISPATCH_BATCH task kernels as FireAndForget per invocation,
// then tail-launches itself for the remainder, bounding the CUDA hardware launch queue depth.
template <typename Executor>
__global__ void dispatch_large_tasks_kernel(Executor* executor, uint32_t round, uint32_t queue_id,
                                             uint64_t task_offset, uint64_t total_tasks,
                                             uint64_t queue_threads_per_task) {
    ANDES_FPROF_SPAN(C_DISP);
    if (threadIdx.x != 0) return;

    uint64_t batch_end = task_offset + ANDES_LARGE_TASK_DISPATCH_BATCH;
    if (batch_end > total_tasks) batch_end = total_tasks;

    for (uint64_t task_id = task_offset; task_id < batch_end; task_id++) {
        auto task = executor->get_task(round, queue_id, task_id);
        andes_assert(task != nullptr, "dispatch_large_tasks_kernel: null task at id ", task_id, "\n");

        if (ANDES_ONE_TASK_KERNEL && ANDES_TASK_DIRECT_DISPATCH(task)) {
            uint64_t n_logical = task->n_threads_in_task;
            uint32_t bs = task->block_size;
            uint32_t tasks_per_cuda_block = Executor::ExecutorBlockSize / bs;
            if (tasks_per_cuda_block == 0) tasks_per_cuda_block = 1;
            uint64_t total_blocks_needed = (n_logical + tasks_per_cuda_block - 1) / tasks_per_cuda_block;

            if (task->fast_reduce) {
                task->launch_custom_kernel((void*)executor, round, n_logical,
                                           (uint32_t)total_blocks_needed, executor->smem_bytes);
            } else {
                uint32_t max_b = executor->max_blocks();
                uint64_t n_blocks = total_blocks_needed < max_b ? total_blocks_needed : max_b;
                process_single_task_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, executor->smem_bytes, cudaStreamFireAndForget>>>(
                    executor, task, task->run_direct, round, n_logical, executor->smem_bytes, bs, (uint32_t)n_blocks);
            }
        } else {
            // Fallback: virtual dispatch for one task at task_id.
            // Cap the grid at max_blocks() — process_tasks_kernel_single uses a
            // grid-stride loop so all logical threads are covered regardless.
            uint32_t max_b = executor->max_blocks();
            uint64_t n_blocks_needed = (queue_threads_per_task - 1ULL) / Executor::ExecutorBlockSize + 1;
            uint64_t n_blocks = n_blocks_needed < max_b ? n_blocks_needed : max_b;
            process_tasks_kernel_single<Executor><<<n_blocks, Executor::ExecutorBlockSize, executor->smem_bytes, cudaStreamFireAndForget>>>(
                executor, round, queue_id, executor->smem_bytes, task_id);
        }
        ANDES_STATS_INC(stats_cdp_launches);
    }

    // Tail-launch self for the next batch; takes over our hardware-queue slot.
    if (batch_end < total_tasks) {
        dispatch_large_tasks_kernel<Executor><<<1, 1, 0, cudaStreamTailLaunch>>>(
            executor, round, queue_id, batch_end, total_tasks, queue_threads_per_task);
    }
}


// Controller of executor
// handles task dispatch, self-scheduling, cleanup, and termination.
template <typename Executor, typename Task>
__global__ void executor_main_kernel(Executor * executor, uint32_t round){

#if ANDES_PDL && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Round 0 is host-launched with programmatic stream serialization (see
    // launch_tasks): it may start while the preceding submit kernel still runs.
    // griddepcontrol.wait blocks until that kernel has completed and its writes
    // are visible -- the same guarantee ordinary stream order gives, minus the
    // launch latency. (A no-op when the launch was not programmatic.)
    if (round == 0 && threadIdx.x == 0 && blockIdx.x == 0) ANDES_CTRL_STAMP(8);
    if (round == 0) ANDES_PDL_WAIT();
#endif
    if (round == 0 && threadIdx.x == 0 && blockIdx.x == 0) ANDES_CTRL_STAMP(9);
    if (threadIdx.x == 0 && blockIdx.x == 0) ANDES_DBG_EV(1, round);
    __threadfence();

    __shared__ int live_kernel_launches;
    __shared__ long long round_start_clock;   // always-on: auto-coarsening knee detection
#if ANDES_ELIDE_FINAL_ROUND
    __shared__ unsigned long long round_n_tasks;   // tasks dispatched this round (all queues)
    __shared__ int typed_launch_queue;              // queue whose single task this controller launched itself
    __shared__ int next_nonempty;                   // some queue already holds work for the next round
#endif
#ifdef ANDES_STATS
    __shared__ unsigned long long round_task_count;
#endif

    live_kernel_launches = 0;
    round_start_clock = clock64();
#if ANDES_ELIDE_FINAL_ROUND
    round_n_tasks = 0;
    typed_launch_queue = -1;
    next_nonempty = 0;
#endif
#ifdef ANDES_FLOW_PROFILE
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ::andes::fprof::cur_round = round; atomicMax(&::andes::fprof::max_round, round);
        ::andes::fprof::ev(::andes::fprof::CTRL_BEG, round, 0, 0, ::andes::fprof::now());
    }
    __syncthreads();
#endif
    if (threadIdx.x == 0 && blockIdx.x == 0) executor->inline_launch_used[round % 3] = 0u;
#ifdef ANDES_STATS
    round_task_count = 0;
#endif

    // Reset auto-coarsening knee state at the start of each run (round 0).
    if (round == 0 && threadIdx.x == 0 && blockIdx.x == 0) {
        executor->auto_floor_clock = ~0ULL;
        executor->auto_saturated   = 0;
        executor->auto_round       = 0;
    }

#ifdef ANDES_PHASE3_TIMING
    // Log one timestamp + cumulative alloc count per round, from thread 0
    // of the controller. Lets us reconstruct per-round wall time AND per-
    // round allocation volume from the PHASE3_TIMING output:
    //   wall time round R  = ROUND_BOUNDARY[R+1].clock - ROUND_BOUNDARY[R].clock
    //   allocs  in round R = ROUND_BOUNDARY[R+1].alloc_count - ROUND_BOUNDARY[R].alloc_count
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long _t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t));
        unsigned long long _ac = atomicAdd(&andes_global_malloc_count, 0ULL);
        unsigned long long _ab = atomicAdd(&andes_global_malloc_bytes, 0ULL);
        printf("PHASE3_TIMING ROUND_BOUNDARY round=%u clock=%llu alloc_count=%llu alloc_bytes=%llu\n",
               round, _t, _ac, _ab);
    }
#endif

    __syncthreads();

    //read n_tasks in next round

    uint64_t tid = gpu_error::get_tid();

    uint32_t n_queues = executor->n_queues;

    uint32_t task_type = tid/n_queues;

    uint32_t queue_id = tid % n_queues;

    if (tid > n_queues*2) return;

    if (tid == 0) { ANDES_STATS_INC(stats_rounds); }

    //if (tid == 0) printf("Controller starting round %u\n", round);


    //only two kinds of tasks - dispatch and cleanup. If you run more than that your behavior is incorrect.
    //andes_assert(task_type < 2, "Dispatch has scheduled a task with id ", tid, " and task type ", task_type, ".\n");

    uint64_t my_queue_threads_per_task = 1ULL << queue_id;

    if (task_type == 0){

        uint64_t n_tasks_in_round = executor->get_n_live_tasks(round, queue_id);
#ifdef ANDES_FLOW_PROFILE
        if (n_tasks_in_round) atomicAdd(&::andes::fprof::r_tasks[round % ::andes::fprof::RMAX], (unsigned long long)n_tasks_in_round);
        if (n_tasks_in_round) ANDES_FPROF_PH(PH_DISPATCH_BEG, queue_id, n_tasks_in_round);
#endif

#ifdef ANDES_STATS
        if (n_tasks_in_round > 0) {
            atomicAdd(&round_task_count, (unsigned long long)n_tasks_in_round);
        }
#endif
#if ANDES_ELIDE_FINAL_ROUND
        if (n_tasks_in_round > 0) atomicAdd(&round_n_tasks, (unsigned long long)n_tasks_in_round);
#endif

        if (n_tasks_in_round == 1 && my_queue_threads_per_task > Executor::ExecutorBlockSize && ANDES_ONE_TASK_KERNEL){

            auto task = executor->get_task(round, queue_id, 0);

            if (ANDES_TASK_DIRECT_DISPATCH(task)) {

                uint64_t n_logical_tasks = task->n_threads_in_task;
                uint32_t bs = task->block_size;

                uint32_t tasks_per_cuda_block = Executor::ExecutorBlockSize / bs;
                if (tasks_per_cuda_block == 0) tasks_per_cuda_block = 1;
                uint64_t total_blocks_needed = (n_logical_tasks + tasks_per_cuda_block - 1) / tasks_per_cuda_block;

                if (task->fast_reduce) {
                    uint32_t launch_smem = executor->smem_bytes;
                    if (round == 0) ANDES_CTRL_STAMP(10);
                    task->launch_custom_kernel((void*)executor, round, n_logical_tasks, (uint32_t)total_blocks_needed, launch_smem);
                    if (round == 0) ANDES_CTRL_STAMP(11);
                    ANDES_STATS_INC(stats_cdp_launches);
                    live_kernel_launches = 1;
#if ANDES_ELIDE_FINAL_ROUND
                    typed_launch_queue = (int)queue_id;
#endif
                } else {
                    uint32_t max_b = executor->max_blocks();
                    uint64_t n_blocks = total_blocks_needed < max_b ? total_blocks_needed : max_b;
                    uint32_t launch_smem = executor->smem_bytes;
                    process_single_task_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, launch_smem, cudaStreamFireAndForget>>>(executor, task, task->run_direct, round, n_logical_tasks, launch_smem, bs, (uint32_t)n_blocks);
                    ANDES_STATS_INC(stats_cdp_launches);
                    live_kernel_launches = 1;
                }

            } else {
                // Fallback: task doesn't support devirtualized dispatch.
                // Route through process_tasks_kernel_single with a grid
                // capped at max_blocks() — otherwise a large queue (e.g.
                // 128M threads_per_task) launches >500K blocks for one
                // task, wasting hardware queue depth. The single-task
                // grid-stride kernel covers all logical threads with
                // any cap. (Was: uncapped process_tasks_kernel.)
                uint32_t max_b = executor->max_blocks();
                uint64_t n_blocks_needed = (my_queue_threads_per_task - 1ULL)
                                           / Executor::ExecutorBlockSize + 1;
                uint64_t n_blocks = n_blocks_needed < max_b ? n_blocks_needed : max_b;
                process_tasks_kernel_single<Executor><<<n_blocks, Executor::ExecutorBlockSize, executor->smem_bytes, cudaStreamFireAndForget>>>(
                    executor, round, queue_id, executor->smem_bytes, 0);
                ANDES_STATS_INC(stats_cdp_launches);
                live_kernel_launches = 1;
            }

        } else if (n_tasks_in_round != 0 && my_queue_threads_per_task >= ANDES_LARGE_TASK_THRESHOLD) {

            // Large-task queue with multiple tasks: use the CDP2 recursive dispatcher
            // to keep the CUDA hardware launch queue bounded.
            dispatch_large_tasks_kernel<Executor><<<1, 1, 0, cudaStreamFireAndForget>>>(
                executor, round, queue_id, 0, n_tasks_in_round, my_queue_threads_per_task);
            ANDES_STATS_INC(stats_cdp_launches);
            live_kernel_launches = 1;

        } else if (n_tasks_in_round != 0){

            //printf("Launching %lu tasks in queue %u\n", n_tasks_in_round, queue_id);

            uint64_t n_threads = n_tasks_in_round * my_queue_threads_per_task;

            uint64_t n_blocks = (n_threads-1ULL)/Executor::ExecutorBlockSize+1;

            process_tasks_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, executor->smem_bytes, cudaStreamFireAndForget>>>(executor, round, queue_id, my_queue_threads_per_task, n_tasks_in_round, executor->smem_bytes);
#ifdef ANDES_DEBUG
            {
                // cudaGetLastError works in device code under CDP2 (CUDA 12+).
                // Surface CDP launch failures (e.g. cudaErrorInvalidConfiguration
                // when per-block smem exceeds the device cap) that the runtime
                // otherwise drops silently for fire-and-forget kernels.
                cudaError_t err_after = cudaGetLastError();
                if (err_after != cudaSuccess) {
                    printf("CDP launch FAILED: process_tasks_kernel "
                           "queue=%u n_tasks=%llu n_blocks=%llu block=%u smem=%u "
                           "round=%u -> cudaError=%d (%s)\n",
                           queue_id,
                           (unsigned long long)n_tasks_in_round,
                           (unsigned long long)n_blocks,
                           Executor::ExecutorBlockSize,
                           executor->smem_bytes,
                           round,
                           (int)err_after,
                           cudaGetErrorString(err_after));
                }
            }
#endif
            ANDES_STATS_INC(stats_cdp_launches);
            live_kernel_launches = 1;

        }

        if (n_tasks_in_round) ANDES_FPROF_PH(PH_DISPATCH_END, queue_id, n_tasks_in_round);
        if (n_tasks_in_round) ANDES_DBG_EV(2, ((unsigned long long)round << 40) | ((unsigned long long)queue_id << 32) | (n_tasks_in_round & 0xffffffffull));

    } else if (task_type == 1) {

        //cleanup is super cheap
        // just set queue ID to 0!
        uint64_t n_tasks_in_queue = executor->reset_queue(round, queue_id);

        if (n_tasks_in_queue != 0){
            ANDES_FPROF_PH(PH_CLEAN_BEG, queue_id, n_tasks_in_queue);

            uint64_t n_blocks = (n_tasks_in_queue-1)/executor->slots_per_block()+1;

            // Size the FREE grid off the task count (capped at max_blocks(),
            // grid-strided) — NOT off n_blocks (= n_tasks/slots_per_block),
            // which under-occupied the GPU for large slots_per_block.
            // clean_tasks_kernel tail-launches the O(n_blocks) metadata reset
            // once all frees complete.
            uint32_t max_b     = executor->max_blocks();
            uint64_t free_grid = (n_tasks_in_queue + Executor::ExecutorBlockSize - 1) / Executor::ExecutorBlockSize;
            if (free_grid > max_b) free_grid = max_b;
            if (free_grid == 0)    free_grid = 1;

#if ANDES_INLINE_CLEAN_MAX > 0
            if (n_tasks_in_queue <= ANDES_INLINE_CLEAN_MAX) {
                // Same two phases as clean_tasks_kernel -> reset_blocks_kernel,
                // sequenced by this one thread: every read_task() completes
                // before any block_base is nulled. This queue was dispatched last
                // round, so all of its kernels have finished.
                for (uint64_t task_id = 0; task_id < n_tasks_in_queue; task_id++) {
                    auto task = executor->get_reset_task(round, queue_id, task_id);
                    andes_assert(task != nullptr, "inline clean: get_reset_task returned nullptr (round=", round,
                                 ", queue_id=", queue_id, ", task_id=", task_id, ")\n");
                    if (!task->is_embedded) andes::global_free(task);
                }
                __threadfence();
                for (uint64_t block_id = 0; block_id < n_blocks; block_id++)
                    executor->queue_reset_block(round, queue_id, block_id);
                __threadfence();
            } else
#endif
            {
            clean_tasks_kernel<Executor><<<free_grid, Executor::ExecutorBlockSize, 0, cudaStreamFireAndForget>>>(executor, round, queue_id, n_blocks, n_tasks_in_queue);
            ANDES_STATS_INC(stats_cdp_launches);
            }
            ANDES_FPROF_PH(PH_CLEAN_END, queue_id, n_tasks_in_queue);

        }


    } else {
        //one thread releases free queue
        andes_assert(task_type == 2 && queue_id == 0, "Bad thread selector admitted task type ", task_type, " with queue_id ", queue_id, " TID ", gpu_error::get_tid(), "\n");

        uint64_t deferred_frees = executor->get_deferred_frees_count();

        if (deferred_frees != 0){
            ANDES_FPROF_PH(PH_FREE_BEG, 0, deferred_frees);

#ifdef ANDES_STATS
            // Track drain volume per-round + total. Replaces a per-round
            // printf that became noisy once Phase 1/2/3 defer_free(N=1)
            // landed (every aggregate flow now drains every round). Same
            // motivation as main's deletion of the per-round printf; we
            // simply route the data through the stats counters instead.
            uint32_t stats_slot = round % ANDES_STATS_MAX_ROUNDS;
            atomicAdd(&executor->stats_round_deferred_frees[stats_slot], deferred_frees);
            atomicAdd(&executor->stats_total_deferred_frees, deferred_frees);
#endif

            uint64_t n_deferred_blocks = (deferred_frees-1)/executor->slots_per_block()+1;
            uint32_t prev_active_queue = executor->free_queue.get_active_queue();

            drain_free_queue<Executor><<<(deferred_frees-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, deferred_frees, n_deferred_blocks, round);
            // Launch swap in *parent's* tail stream so drain → swap →
            // exec_main(round+1) serialize FIFO. Previously swap was
            // tail-launched from inside drain (a different per-grid tail
            // stream), which raced with the next exec_main and required
            // a load-bearing printf inside drain to win the race
            // accidentally. Now that the swap launch lives next to the
            // drain launch in parent's tail stream, no race window.
            swap_and_drain_free_queues<Executor><<<(n_deferred_blocks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, n_deferred_blocks, prev_active_queue, round);
            ANDES_FPROF_PH(PH_FREE_END, 0, deferred_frees);


        }


    }

    __syncthreads();
    if (tid == 0) ANDES_FPROF_PH(PH_SYNC, 0, 0);
    if (tid == 0 && round == 0) ANDES_CTRL_STAMP(18);
#if ANDES_ELIDE_FINAL_ROUND
    // Final-round elision input, one queue per thread (all submits of this round are
    // done: they happen synchronously in the dispatch above, before the barrier).
    if (round_n_tasks == 1 && typed_launch_queue >= 0 && tid < executor->n_queues &&
        executor->queue_has_next_round_work(round, (uint32_t)tid))
        next_nonempty = 1;
#endif
    //children must be done.
    //__threadfence();

    // ── Auto-coarsening knee detection (always-on, tid 0) ──────────────────
    // FRONTIER GATE: only latch when the live frontier reaches ~one GPU wave —
    // otherwise a compute-heavy body (rounds exceed the dispatch floor from round
    // 0 regardless of frontier, e.g. karatsuba) false-saturates and serializes
    // huge work on one thread. Spawn-bound recurses grow past one wave, so the
    // gate lets them through while blocking the compute-heavy misfire.
    if (tid == 0) {
        unsigned long long rc       = (unsigned long long)(clock64() - round_start_clock);
        unsigned long long floor    = executor->auto_floor_clock;
        unsigned int       r        = executor->auto_round;
        unsigned long long frontier = executor->get_n_live_tasks(round, 0);
        unsigned long long min_wave = (unsigned long long)executor->num_sms * Executor::ExecutorBlockSize;
        constexpr unsigned int WARMUP = 3;
        if (!executor->auto_saturated) {
            if (r >= WARMUP && floor != ~0ULL && rc > floor + (floor >> 3) && frontier >= min_wave) {
                executor->auto_saturated = 1;         // knee passed + a full wave of work -> fold from here
            } else if (rc < floor) {
                executor->auto_floor_clock = rc;      // track the flat floor (running min)
            }
        }
        executor->auto_round = r + 1;
    }
    __syncthreads();

#ifdef ANDES_STATS
    if (tid == 0) {
        uint32_t slot = round % ANDES_STATS_MAX_ROUNDS;
        executor->stats_round_tasks[slot] = round_task_count;
        executor->stats_round_clock[slot] = (unsigned long long)(clock64() - round_start_clock);
        atomicAdd(&executor->stats_total_tasks, round_task_count);
        
        // Count gallatin segments in use, broken out by tree_id so we can
        // see fragmentation across the segregated buckets (the Billion
        // perf flake was traced to tree-0 32 KB-class exhaustion despite
        // the global pool having headroom — fixed by the stride-1 Phase 3
        // change in e1d6257, which halved per-AggNode slot memory).
        auto* alloc = ANDES_STATS_SEGMENTS ? andes::global_gallatin_singleton::instance() : nullptr;
        if (alloc != nullptr) {
            uint64_t n_segs = alloc->table->num_segments;
            uint64_t active = 0;
            for (int t = 0; t < Executor::STATS_MAX_TREES; ++t) {
                executor->stats_round_segs_per_tree[slot][t] = 0;
            }
            for (uint64_t s = 0; s < n_segs; s++) {
                if (alloc->table->active_counts[s] != -1) {
                    active++;
                    // read_tree_id returns ~0u (uint16_t) for un-assigned
                    // segments and a 0..num_trees-1 value otherwise.
                    uint16_t tid_seg = alloc->table->read_tree_id(s);
                    if (tid_seg < Executor::STATS_MAX_TREES) {
                        executor->stats_round_segs_per_tree[slot][tid_seg]++;
                    }
                }
            }
            executor->stats_round_alloc_segments[slot] = active;
        }
    }
    __syncthreads();
#endif

#ifdef ANDES_FLOW_PROFILE
    if (tid == 0) ::andes::fprof::ev(::andes::fprof::CTRL_END, round, 0, 0, ::andes::fprof::now());
#endif
#if ANDES_ELIDE_FINAL_ROUND
    // Final-round elision. If this round's only task was a typed (fast_reduce)
    // task whose kernel this controller launched itself, nothing can enqueue
    // work any more: typed kernels never submit or defer (any continuation is
    // created synchronously by launch_custom_kernel, above, and would be visible
    // in the queues now). If the next round's queues, the holder queue and the
    // free queue are all empty, round+1 would only free this task and find
    // nothing -- so free it here (the kernel holds no reference to the task
    // object: KernelArgs are copied by value, as on the inline-spawn path) and
    // end the run now instead of paying a whole controller round.
    if (tid == 0 && round == 0) ANDES_CTRL_STAMP(19);
    if (tid == 0 && gridDim.x == 1 && live_kernel_launches && round_n_tasks == 1 && typed_launch_queue >= 0 &&
        !next_nonempty && executor->deferred_queues_empty() &&
        *reinterpret_cast<volatile unsigned int*>(&executor->chain_pending) == 0u) {
        if (round == 0) ANDES_CTRL_STAMP(12);
        const uint32_t q = (uint32_t)typed_launch_queue;
        const uint64_t n_done = executor->reset_queue(round + 1, q);      // the queue dispatched this round
        for (uint64_t task_id = 0; task_id < n_done; task_id++) {
            auto task = executor->get_reset_task(round + 1, q, task_id);
            andes_assert(task != nullptr, "final-round elision: get_reset_task returned nullptr\n");
            if (!task->is_embedded) andes::global_free(task);
        }
        __threadfence();
        if (n_done != 0) {
            const uint64_t n_blocks = (n_done - 1) / executor->slots_per_block() + 1;
            for (uint64_t block_id = 0; block_id < n_blocks; block_id++) executor->queue_reset_block(round + 1, q, block_id);
        }
        __threadfence();
        if (round == 0) ANDES_CTRL_STAMP(13);
        live_kernel_launches = 0;    // -> the termination branch below
    }
#endif
    if (tid == 0){

        if (live_kernel_launches){
            //relaunch!
            ANDES_FPROF_PH(PH_RELAUNCH_BEG, 0, 0);
            if (round == 0) ANDES_CTRL_STAMP(22);
            ANDES_DBG_EV(3, round);
            executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);
            ANDES_FPROF_PH(PH_RELAUNCH_END, 0, 0);
            if (round == 0) ANDES_CTRL_STAMP(23);
        } else {
            //global cleanup (if there is any.)

            uint64_t deferred_tasks = executor->get_deferred_tasks_count();
            ANDES_DBG_EV(4, ((unsigned long long)round << 32) | (deferred_tasks & 0xffffffffull));

            if (deferred_tasks != 0){

                //printf("Holder Queue processing %lu deferred_tasks\n", deferred_tasks);

                uint64_t n_deferred_blocks = (deferred_tasks-1)/executor->slots_per_block()+1;

                drain_holder_queue<Executor><<<(deferred_tasks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, deferred_tasks, n_deferred_blocks, round);

                executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);

            } else {
                for (int i = 0; i < 3; i++) executor->inline_launch_used[i] = Executor::INLINE_LAUNCH_CLOSED;
                andes_assert(executor->verify_clean(), "Cleanup check failed to start\n");
            }

            
        }

    }



}

} // anonymous namespace


/**
 * Executor - The executor is in charge of running tasks.
 * Tasks are enqueued in a bulk synchronous phase
 * Three queues are used to execute the tasks efficiently
 * In a given round:
 *  - one queue runs holds tasks being currently run
 *  - one queue accumulates new tasks
 *  - one queue releases tasks.
 */
template <typename Task = GpuTaskBase*, uint32_t executorBlockSize=256>
class Executor {
public:

    using my_type = Executor<Task, executorBlockSize>;

    // Public alias so kernels templated on Executor can cast back to the
    // queue's element type without re-deriving it (drain_free_queue uses
    // this when re-enqueuing counter-bearing entries).
    using TaskType = Task;

    using MultiQueueType = MultiQueue<Task>;

    using smemAllocType = smem_allocator;

    using HolderQueueType = HolderQueue<Task>;

    using FreeQueueType = HolderQueue<Task, true>;

    static constexpr uint32_t ExecutorBlockSize = executorBlockSize;

    // ExecutorBlockSize is the CUDA blockDim of every process_*_kernel launch.
    // Above 256 the recursive CDP kernels exceed the per-block resource budget
    // (registers) on current archs (observed on sm_120): the fire-and-forget
    // child launch is silently dropped — no work runs and cudaGetLastError
    // reports success — so flows appear to "do nothing" with no diagnostic.
    // Cap it here so the failure is a clear compile-time error instead. This
    // also bounds .block<N>(), which requires N <= ExecutorBlockSize.
    static_assert(executorBlockSize <= 256,
        "ExecutorBlockSize must be <= 256: larger CUDA blocks silently fail to "
        "launch the executor's CDP kernels (resource limits). For per-task "
        "thread counts use .block<N>() with N <= 256.");

    static_assert(sizeof(Task) == 8, "Bad task size");

    andesMemPool<Task> * memory_pool;

    //queues are allocated contiguously.
    MultiQueueType queues[3];

    HolderQueueType holder_queue;

    FreeQueueType free_queue;

    //number of queues in each multiQueue - used to control parallelism.
    uint32_t n_queues;

    uint32_t smem_bytes;

    uint32_t num_sms;
    // Max resident threads per SM (device property). Used by the frontier
    // .saturate() auto-knee: one "GPU wave" of tasks = num_sms × this (FULL
    // occupancy), not one block/SM. Defaults to 2048 if the query is skipped.
    uint32_t max_threads_per_sm = 2048;

    // Runtime knee-detected auto-coarsening (Lever B, no knob) — see the main
    // andes repo for the full rationale. Grows the recurse frontier while
    // per-round clocks sit on the flat dispatch floor, latches once a round
    // rises above it; recurse->reduce nodes with .saturate() then fold. Reset
    // per run at round 0.
    unsigned long long auto_floor_clock;
    unsigned int       auto_saturated;
    unsigned int       auto_round;

    // Inline-launch budget (ANDES_INLINE_SPAWN_LAUNCH). A FOR_EACH whose child
    // is a typed (fast_reduce) task may launch that child's kernel directly in
    // the current round instead of queueing it for the next one. The budget
    // bounds how many such device launches one round can issue (so a wide
    // frontier of spawning tasks cannot flood the CDP pending-launch pool —
    // anything past the budget takes the normal queued path). Slot round%3 is
    // opened (zeroed) by the controller at the start of round `round` and every
    // slot is closed outside launch_tasks, so spawns run outside the executor
    // (e.g. inline Group 0 in submit_with_future_kernel) always queue.
    unsigned int       inline_launch_used[3];
    // ANDES_LAZY_SEED: set while a run-mode seed drives the run (seed_run_begin/end);
    // any submit/defer/defer_free meanwhile sets seed_run_queued, so the seed knows
    // whether the round-0 controller is needed at all.
    unsigned int       seed_run_active;
    unsigned int       seed_run_queued;
    // ANDES_STAGE_CHAIN: typed-stage chains in flight (a continuation kernel is
    // tail-launched and has not finished yet). The controller must not elide the
    // final round while one runs: a chain can still submit work for round+1.
    unsigned int       chain_pending;

#ifdef ANDES_STATS
    unsigned long long stats_cdp_launches;
    unsigned long long stats_rounds;
    unsigned long long stats_total_tasks;
    unsigned long long stats_total_deferred_frees;  // total entries the drain has processed (counter=0 freed + counter>0 re-enqueued)
    // Per-round ring buffer
    unsigned long long stats_round_tasks[ANDES_STATS_MAX_ROUNDS];
    unsigned long long stats_round_clock[ANDES_STATS_MAX_ROUNDS];
    unsigned long long stats_round_alloc_segments[ANDES_STATS_MAX_ROUNDS];  // gallatin segments in use
    unsigned long long stats_round_deferred_frees[ANDES_STATS_MAX_ROUNDS];  // entries processed by drain_free_queue per round
    // Per-round gallatin segment count broken out by tree_id. Tracks the
    // segregated-fit allocator's bucket distribution to diagnose fragmentation:
    // a tree saturating its allocated segments while other trees stay idle
    // indicates pool-class imbalance even when total bytes look fine. Gallatin
    // default config has 9 trees (sizes 16-4096 B); cap at 16 for safety.
    static constexpr int STATS_MAX_TREES = 16;
    unsigned long long stats_round_segs_per_tree[ANDES_STATS_MAX_ROUNDS][STATS_MAX_TREES];

    // Occupancy of the typed fast-path kernels (typed_reduce_kernel /
    // typed_run_close_blockwise / typed_run_kernel) captured at the CDP launch
    // site, where the exact instantiation + launch config are concrete. Those
    // kernels are launched device-side and their type depends on the flow's
    // holder chain, so the host can't take their address; instead the device
    // queries cudaFuncGetAttributes + cudaOccupancyMaxActiveBlocksPerMultiprocessor
    // (both work under CDP/RDC) once per distinct (kind,block,smem) and stores
    // it here for print_stats() to render. Slots are claimed race-safely
    // (atomicCAS on the key) since the launcher runs on an arbitrary single
    // thread per queue.
    static constexpr int STATS_MAX_TYPED = 8;
    unsigned long long stats_typed_key[STATS_MAX_TYPED];      // packed (kind,block,smem); 0 = empty
    unsigned int       stats_typed_regs[STATS_MAX_TYPED];
    unsigned int       stats_typed_spill[STATS_MAX_TYPED];     // per-thread local (spill) bytes
    unsigned int       stats_typed_static_smem[STATS_MAX_TYPED];
    unsigned int       stats_typed_blocks_sm[STATS_MAX_TYPED];        // static ceiling @ launched smem
    unsigned int       stats_typed_blocks_possible[STATS_MAX_TYPED];  // reg/blocksize max @ 0 dyn smem
    unsigned int       stats_typed_smem_used[STATS_MAX_TYPED];        // 1 if a block ever touched its smem allocator
    unsigned long long stats_typed_cycles[STATS_MAX_TYPED];           // summed per-block clock64 span (work proxy)
    unsigned long long stats_typed_launches[STATS_MAX_TYPED];

    // kind codes for stats_typed_key
    static constexpr unsigned TYPED_KIND_REDUCE          = 0u;
    static constexpr unsigned TYPED_KIND_CLOSE_BLOCKWISE = 1u;
    static constexpr unsigned TYPED_KIND_CLOSE_GRIDSTRIDE= 2u;

    static __host__ __device__ unsigned long long typed_key(unsigned kind, unsigned block, unsigned smem) {
        return ((unsigned long long)(kind + 1u) << 40)
             | ((unsigned long long)(block & 0xFFFFu) << 24)
             | (unsigned long long)(smem & 0xFFFFFFu);
    }

    // Race-safe record of one typed-kernel launch. Claims a slot by CAS on the
    // key; the claiming thread does the (one-time) occupancy query. `fn` is a
    // device-visible pointer to the concrete __global__ instantiation.
    template<typename KernelFn>
    __device__ void stats_record_typed_kernel(unsigned kind, KernelFn fn, unsigned block_sz, unsigned smem) {
        unsigned long long key = typed_key(kind, block_sz, smem);
        for (int i = 0; i < STATS_MAX_TYPED; ++i) {
            unsigned long long prev = atomicCAS(&stats_typed_key[i], 0ULL, key);
            if (prev == 0ULL) {
                cudaFuncAttributes attr;
                if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) {
                    stats_typed_regs[i]        = (unsigned)attr.numRegs;
                    stats_typed_spill[i]       = (unsigned)attr.localSizeBytes;
                    stats_typed_static_smem[i] = (unsigned)attr.sharedSizeBytes;
                }
                int nb = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, (int)block_sz, (size_t)smem) == cudaSuccess)
                    stats_typed_blocks_sm[i] = (unsigned)nb;
                // "possible" = same kernel with ZERO dynamic smem (reg/blocksize
                // ceiling). The host report contrasts this with the CDP-measured
                // achieved to flag occupancy lost to the smem reservation.
                int nb0 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb0, fn, (int)block_sz, (size_t)0) == cudaSuccess)
                    stats_typed_blocks_possible[i] = (unsigned)nb0;
                __threadfence();
                atomicAdd(&stats_typed_launches[i], 1ULL);
                return;
            }
            if (prev == key) { atomicAdd(&stats_typed_launches[i], 1ULL); return; }
        }
        // table full — drop (STATS_MAX_TYPED distinct configs already recorded)
    }

    // Called at the END of a typed kernel (thread 0 per block) to record whether
    // the smem allocator was actually touched (turns the report's smem warning
    // from "if you never allocate" into a definitive verdict) and to accumulate a
    // per-block clock64 span as a work proxy for time attribution. Matches the
    // slot claimed by stats_record_typed_kernel via the same (kind,block,smem) key
    // (block == blockDim.x, smem == the launched dyn-smem == allocator capacity).
    // Best-effort: if the slot isn't claimed yet (launch/record race) the sample
    // is dropped. ANDES_STATS-only — never compiled into normal runs.
    __device__ void stats_mark_typed_run(unsigned kind, unsigned block_sz, unsigned smem,
                                         bool smem_used, unsigned long long cycles) {
        unsigned long long key = typed_key(kind, block_sz, smem);
        for (int i = 0; i < STATS_MAX_TYPED; ++i) {
            unsigned long long k = stats_typed_key[i];
            if (k == key) {
                if (smem_used) atomicOr(&stats_typed_smem_used[i], 1u);
                atomicAdd(&stats_typed_cycles[i], cycles);
                return;
            }
            if (k == 0ULL) return;   // reached the unclaimed tail — slot not recorded yet
        }
    }
#endif

    __device__ uint32_t max_blocks() const { return num_sms * ANDES_REDUCE_BLOCKS_PER_SM; }

    // Host-readable copy of n_queues. This object is device-resident (the
    // pointer returned by generate_on_device / builder().build() lives in
    // device memory), so the field is fetched with a small D2H copy. Lets
    // host-side flow builders (e.g. load_buffer) validate a planned for_each
    // spawn's thread count against the queue array before submit() indexes it
    // out of bounds — the device-side bounds check in MultiQueue::enqueue is
    // ANDES_DEBUG-only, so in Release an under-sized executor silently corrupts
    // the heap. Intended for one-shot setup paths, not hot loops.
    __host__ uint32_t host_n_queues() const {
        uint32_t v = 0;
        cudaMemcpy(&v, &this->n_queues, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        return v;
    }

    // Largest n_threads_in_task the queue array can index without overflow.
    // The bucket is next_pow2_bit(n), which must stay < n_queues; since
    // max_threads_per_task(N) builds n_queues = log2(N) + 1, the safe ceiling
    // is 2^(n_queues - 1). A spawn whose threads/task exceeds this overflows
    // queues[].
    __host__ uint64_t host_max_threads_per_task() const {
        uint32_t nq = host_n_queues();
        return nq == 0 ? 0ull : (1ull << (nq - 1));
    }

    /**
     * @brief Fluent builder for Executor — named-parameter alternative to generate_on_device().
     *
     * Replaces raw positional args with self-documenting setters. Defaults are
     * provisioned large (see Builder) to cover most apps unmodified; override to
     * shrink a small pipeline's footprint:
     * @code
     * auto exec = Executor::builder()
     *     .max_threads_per_task(1024)   // power of 2; covers tasks up to that block size
     *     .tasks_per_queue(1'000'000)   // capacity per task-size bucket
     *     .pool_capacity(10'000'000)    // total task slots in the device memory pool
     *     .build();
     * @endcode
     *
     * All setters return *this so they chain. `generate_on_device(...)` still works
     * for direct positional construction.
     */
    struct Builder {
        // Defaults — provisioned large so a bare builder().build() covers most
        // applications (deep recurse / wide for_each fan-out) without tuning.
        // Invariant: pool_blocks_ * slots_per_block_ >= tasks_per_queue_, so a
        // queue can grow to its full tasks_per_queue_ depth without overflowing
        // block_base[] (indexed by position/slots_per_block; that bound check is
        // ANDES_DEBUG-only, so under-provisioning silently corrupts in Release).
        // pool_blocks_ is a power of two so andesMemPool::allocate_from_pool's
        // `slot % size` ring-wrap is a cheap mask rather than a divide.
        uint32_t n_queues_         = 32;           // max_threads_per_task = 2^31; covers wide DIMS spawns
        uint32_t tasks_per_queue_  = 100'000'000;  // per-size-bucket ring depth
        uint64_t slots_per_block_  = 1024;         // task slots per pool block (kept small)
        uint64_t pool_blocks_      = 131'072;      // 2^17: next pow2 >= ceil(tasks_per_queue_/slots_per_block_)=97657; pool holds 128Mi >= tasks_per_queue_
        uint32_t smem_bytes_       = EXECUTOR_SMEM_SIZE_DEFAULT;

        // When set, build() recomputes pool_blocks_ from the requested capacity
        // and the current slots_per_block_. Lets the user call pool_capacity()
        // and slots_per_block() in either order without surprise.
        bool     use_pool_capacity_ = false;
        uint64_t pool_capacity_     = 0;

        /// Maximum threads per task. Must be a power of 2. Internally this picks
        /// the number of task-size queue buckets (n_queues = log2(N) + 1) so that
        /// tasks with 1, 2, 4, ..., N threads each have a dedicated queue.
        __host__ Builder& max_threads_per_task(uint32_t n) {
            // Find log2; require exact power of 2.
            uint32_t log2 = 0;
            uint32_t v = n;
            while (v > 1) { v >>= 1; log2++; }
            // assert n is a power of 2: (1 << log2) == n
            n_queues_ = log2 + 1;
            return *this;
        }

        /// Per-bucket queue capacity. Total queue slots = max_threads_per_task buckets × tasks_per_queue.
        __host__ Builder& tasks_per_queue(uint32_t n) { tasks_per_queue_ = n; return *this; }

        /// Total task slots in the device memory pool. Splits internally into
        /// pool_blocks × slots_per_block; raise slots_per_block via its setter
        /// to change the split if needed.
        __host__ Builder& pool_capacity(uint64_t n) {
            use_pool_capacity_ = true;
            pool_capacity_     = n;
            return *this;
        }

        /// Override the block count of the underlying memory pool directly.
        /// Mutually exclusive with pool_capacity(); the most recent call wins.
        __host__ Builder& pool_blocks(uint64_t n) {
            use_pool_capacity_ = false;
            pool_blocks_       = n;
            return *this;
        }

        /// Slots per pool block. Default 1024.
        __host__ Builder& slots_per_block(uint64_t n) { slots_per_block_ = n; return *this; }

        /// Per-block shared-memory budget passed to the smem_allocator inside kernels.
        __host__ Builder& smem_bytes(uint32_t n) { smem_bytes_ = n; return *this; }

        __host__ my_type* build() {
            if (use_pool_capacity_) {
                pool_blocks_ = (pool_capacity_ + slots_per_block_ - 1) / slots_per_block_;
                if (pool_blocks_ == 0) pool_blocks_ = 1;
            }
            return my_type::generate_on_device(
                n_queues_, tasks_per_queue_, pool_blocks_, slots_per_block_, smem_bytes_);
        }
    };

    /// Entry point for the fluent builder: `Executor::builder().max_threads_per_task(1024)....build()`.
    __host__ static Builder builder() { return Builder{}; }

    // Force-load the executor's kernels at build time. Under CUDA lazy module
    // loading (the default since 12.x) each kernel is loaded on its first launch,
    // so the first launch_tasks() otherwise pays ~0.6 ms of module loading on the
    // critical path (measured d4067: submit -> controller gap). Querying a
    // kernel's attributes loads it. (Typed kernels and the submit kernel are
    // templated on the submit arguments, so they cannot be named here.)
    // ANDES_NO_PRELOAD=1 keeps the old (lazy) behaviour.
    __host__ static void preload_kernels() {
        const char* off = getenv("ANDES_NO_PRELOAD");
        if (off && *off && *off != '0') return;
        cudaFuncAttributes a;
        cudaFuncGetAttributes(&a, executor_main_kernel<my_type, Task>);
        cudaFuncGetAttributes(&a, process_tasks_kernel<my_type>);
        cudaFuncGetAttributes(&a, process_tasks_kernel_single<my_type>);
        cudaFuncGetAttributes(&a, process_single_task_kernel<my_type>);
        cudaFuncGetAttributes(&a, dispatch_large_tasks_kernel<my_type>);
        cudaFuncGetAttributes(&a, clean_tasks_kernel<my_type>);
        cudaFuncGetAttributes(&a, reset_blocks_kernel<my_type>);
        cudaFuncGetAttributes(&a, drain_holder_queue<my_type>);
        cudaFuncGetAttributes(&a, swap_and_drain_holder_queues<my_type>);
        cudaFuncGetAttributes(&a, close_holder_queue<my_type>);
        cudaFuncGetAttributes(&a, drain_free_queue<my_type>);
        cudaFuncGetAttributes(&a, swap_and_drain_free_queues<my_type>);
        cudaGetLastError();   // a missing instantiation must not poison later error checks
    }

    __host__ static my_type * generate_on_device(uint32_t ext_n_queues, uint32_t tasks_per_queue, uint64_t blocks_in_pool, uint64_t slots_per_block, uint32_t ext_smem_bytes = EXECUTOR_SMEM_SIZE_DEFAULT){

        // Guard: the device allocator must be initialized before an executor is
        // built. Without it, device-side task allocation dereferences a null
        // allocator at launch and crashes with an opaque illegal-address error.
        // Fail here with an actionable message instead.
        if (andes::global_gallatin_singleton::read_instance() == nullptr && !scoped_runtime::allocator_deferred()) {
            fprintf(stderr,
                "[andes] ERROR: Executor built before the device allocator is "
                "initialized. Use `andes::runtime` (or create an `andes::scoped_runtime` / call "
                "init_global_allocator / andes_init) before building an executor.\n");
            return nullptr;
        }

        frontier_warn::init();   // "frontier outgrew its capacity" warning flag (ANDES_FRONTIER_GROW_WARN)

        // Frontier spill (frontier.cuh): a round whose next buffer cannot grow in
        // time pauses and spills the children of its in-flight entries to the
        // CUDA device heap. Make sure the heap can hold that. The limit can only
        // grow before the first kernel that calls malloc; a failure is ignored.
        {
            size_t heap = 0;
            if (cudaDeviceGetLimit(&heap, cudaLimitMallocHeapSize) == cudaSuccess &&
                heap < (size_t)ANDES_FRONTIER_SPILL_HEAP_BYTES) {
                if (cudaDeviceSetLimit(cudaLimitMallocHeapSize, (size_t)ANDES_FRONTIER_SPILL_HEAP_BYTES) != cudaSuccess)
                    (void)cudaGetLastError();
            }
        }

        my_type * host_version = gpu_error::get_host_version();

        gpu_error::device_alloc_failed() = false;
        host_version->memory_pool = andesMemPool<Task>::generate_on_device(blocks_in_pool, slots_per_block);

        for (uint i = 0; i < 3; i++){
            host_version->queues[i].populate_internally(ext_n_queues, tasks_per_queue, host_version->memory_pool);
        }

        // An out-of-memory pool/queue allocation otherwise leaves the executor
        // pointing at unallocated memory: every launch then fails silently and
        // results surface only as "Future not ready" at get().
        if (gpu_error::device_alloc_failed()) {
            fprintf(stderr,
                "[andes] ERROR: Executor build ran out of device memory "
                "(pool_blocks=%llu x slots_per_block=%llu, %u queues x %u tasks). "
                "Shrink the executor or the scoped_runtime heap, or lower cudaLimitStackSize.\n",
                (unsigned long long)blocks_in_pool, (unsigned long long)slots_per_block,
                ext_n_queues, tasks_per_queue);
            return nullptr;
        }

#ifdef ANDES_FLOW_PROFILE
        ::andes::fprof::init_once();
#endif
        host_version->n_queues = ext_n_queues;
        for (int i = 0; i < 3; i++) host_version->inline_launch_used[i] = INLINE_LAUNCH_CLOSED;
        host_version->seed_run_active = 0u;
        host_version->seed_run_queued = 0u;
        host_version->chain_pending = 0u;

        host_version->smem_bytes = ext_smem_bytes;

#ifdef ANDES_DEBUG
        // Sanity-check process_tasks_kernel's STATIC __shared__ budget. If it
        // exceeds 256 B per template instantiation in this TU, user code is
        // likely allocating __shared__ statically inside a task body; that
        // memory aggregates into process_tasks_kernel's per-block smem and
        // can push the kernel past the device cap on per-block smem (notably
        // 48 KB by default on cc 9.x+), which the CDP runtime rejects as
        // cudaErrorInvalidConfiguration with a silent kernel drop on fire-
        // and-forget streams. Route allocations through ctx.allocate() /
        // smem_allocator instead (i.e. DYNAMIC shared memory).
        //
        // Both this function and process_tasks_kernel live in the same TU's
        // anonymous namespace, so we can take the kernel's address directly.
        {
            cudaFuncAttributes _attr{};
            cudaError_t _err = cudaFuncGetAttributes(
                &_attr, process_tasks_kernel<my_type>);
            if (_err == cudaSuccess && _attr.sharedSizeBytes > 256) {
                fprintf(stderr,
                        "[andes warning] process_tasks_kernel<Executor> uses "
                        "%zu B of STATIC __shared__ memory (>256 B threshold). "
                        "Long-lived static __shared__ in task bodies aggregates "
                        "across template instantiations and can exceed the "
                        "device's per-block smem cap. Allocate via ctx.allocate() "
                        "/ smem_allocator (dynamic smem) instead.\n",
                        _attr.sharedSizeBytes);
            }
        }
#endif

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
        host_version->num_sms = (uint32_t)sm_count;
        int max_tpsm = 0;
        cudaDeviceGetAttribute(&max_tpsm, cudaDevAttrMaxThreadsPerMultiProcessor, device);
        host_version->max_threads_per_sm = (max_tpsm > 0) ? (uint32_t)max_tpsm : 2048u;

#ifdef ANDES_STATS
        host_version->stats_cdp_launches = 0;
        host_version->stats_rounds = 0;
        host_version->stats_total_tasks = 0;
        host_version->stats_total_deferred_frees = 0;
        memset(host_version->stats_round_tasks, 0, sizeof(host_version->stats_round_tasks));
        memset(host_version->stats_round_clock, 0, sizeof(host_version->stats_round_clock));
        memset(host_version->stats_round_alloc_segments, 0, sizeof(host_version->stats_round_alloc_segments));
        memset(host_version->stats_round_deferred_frees, 0, sizeof(host_version->stats_round_deferred_frees));
        memset(host_version->stats_round_segs_per_tree, 0, sizeof(host_version->stats_round_segs_per_tree));
        memset(host_version->stats_typed_key, 0, sizeof(host_version->stats_typed_key));
        memset(host_version->stats_typed_regs, 0, sizeof(host_version->stats_typed_regs));
        memset(host_version->stats_typed_spill, 0, sizeof(host_version->stats_typed_spill));
        memset(host_version->stats_typed_static_smem, 0, sizeof(host_version->stats_typed_static_smem));
        memset(host_version->stats_typed_blocks_sm, 0, sizeof(host_version->stats_typed_blocks_sm));
        memset(host_version->stats_typed_blocks_possible, 0, sizeof(host_version->stats_typed_blocks_possible));
        memset(host_version->stats_typed_smem_used, 0, sizeof(host_version->stats_typed_smem_used));
        memset(host_version->stats_typed_cycles, 0, sizeof(host_version->stats_typed_cycles));
        memset(host_version->stats_typed_launches, 0, sizeof(host_version->stats_typed_launches));
#endif

        host_version->holder_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        host_version->free_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        auto* device_version = gpu_error::move_to_device(host_version);

        preload_kernels();
        scoped_runtime::register_executor(device_version);
        return device_version;

    }

    __host__ static void free_on_device(my_type * device_version){
#if ANDES_LAZY_SEED
        lazy_seed::pending(device_version).clear();   // seeds never launched die with the executor
#endif

        my_type * host_version = gpu_error::move_to_host(device_version);

        for (uint32_t i=0; i < 3; i++){
            host_version->queues[i].free_internally(true);
        }

        host_version->holder_queue.free_internally();

        host_version->free_queue.free_internally();

        andesMemPool<Task>::free_on_device(host_version->memory_pool);
        
        cudaFreeHost(host_version);

    }

#ifdef ANDES_STATS
    __host__ static void print_stats(my_type* device_executor) {
        my_type h;
        cudaMemcpy(&h, device_executor, sizeof(my_type), cudaMemcpyDeviceToHost);

        // Per-group breakdown of each flow submitted since the last print
        // (registered host-side at submit — the holder chain + its fusion into
        // task groups is a compile-time type the Executor can't see). For each
        // "block of tasks" (fused group) we show which kernel it dispatches and
        // that kernel's occupancy: typed kernels from the device capture,
        // generic groups from a host query of process_tasks_kernel.
        print_flow_groups(h);

        printf("\n=== Andes Stats ===\n");
        printf("  Executor rounds      : %llu\n", h.stats_rounds);
        printf("  CDP2 kernel launches : %llu\n", h.stats_cdp_launches);
        printf("  Total tasks issued   : %llu\n", h.stats_total_tasks);
        printf("  Deferred frees drained: %llu\n", h.stats_total_deferred_frees);
        
        if (h.stats_rounds > 0) {
            printf("\n  Per-round breakdown:\n");
            uint32_t n_rounds = (uint32_t)h.stats_rounds;
            if (n_rounds > ANDES_STATS_MAX_ROUNDS) n_rounds = ANDES_STATS_MAX_ROUNDS;
            
            unsigned long long total_clocks = 0;
            for (uint32_t i = 0; i < n_rounds; i++) {
                total_clocks += h.stats_round_clock[i];
            }
            
            // Print summary
            unsigned long long max_tasks = 0, max_clock = 0;
            for (uint32_t i = 0; i < n_rounds; i++) {
                if (h.stats_round_tasks[i] > max_tasks) max_tasks = h.stats_round_tasks[i];
                if (h.stats_round_clock[i] > max_clock) max_clock = h.stats_round_clock[i];
            }
            printf("    Max tasks in a round : %llu\n", max_tasks);
            printf("    Max round clocks     : %llu\n", max_clock);
            printf("    Total round clocks   : %llu\n", total_clocks);
            
            // Print all rounds
            for (uint32_t i = 0; i < n_rounds; i++) {
                printf("    Round %4u: %8llu tasks, %12llu clocks, %6llu alloc segments, %8llu deferred frees\n",
                       i, h.stats_round_tasks[i], h.stats_round_clock[i],
                       h.stats_round_alloc_segments[i], h.stats_round_deferred_frees[i]);
            }

            // Per-tree segment breakdown (only print trees that ever held a
            // non-zero count, to keep output compact). Trees with no segments
            // assigned are skipped — common in flows that only stress a few
            // size classes.
            if (!ANDES_STATS_SEGMENTS) printf("\n  (gallatin segment counts disabled: build with -DANDES_STATS_SEGMENTS=1)\n");
            else printf("\n  Per-round gallatin segments by tree_id:\n");
            for (int t = 0; t < my_type::STATS_MAX_TREES; ++t) {
                unsigned long long any = 0;
                for (uint32_t i = 0; i < n_rounds; ++i) {
                    any |= h.stats_round_segs_per_tree[i][t];
                }
                if (any == 0) continue;
                printf("    tree[%2d]: ", t);
                for (uint32_t i = 0; i < n_rounds; ++i) {
                    printf("%6llu ", h.stats_round_segs_per_tree[i][t]);
                }
                printf("\n");
            }
        }
        
        printf("===================\n");

        // Print Gallatin allocator stats
        andes::print_global_stats();

        // Occupancy / shared-memory tuning report for the kernels that ran.
        print_occupancy(h);
    }

    // Occupancy + shared-memory report for the kernels that ran, using the live
    // smem_bytes the flow launched with so the reported blocks/SM reflect exactly
    // what ran. Two groups:
    //   * generic executor kernels (process_tasks_kernel etc.) — what
    //     transform / filter / for_each flows dispatch through. If the limiter is
    //     "dynamic shared memory", lowering Builder::smem_bytes() raises
    //     occupancy; if "registers", the functor is the wall.
    //   * typed fast-path kernels (typed_reduce_kernel / typed_run_*_kernel) —
    //     captured at their device CDP launch site (see stats_record_typed_kernel)
    //     because the host can't take their flow-dependent address. Only rows
    //     for kernels that actually launched this run appear.
    // Public so a flow or user can append their own kernels via
    // andes::report_kernel(...).
    __host__ static void print_occupancy(const my_type& h) {
        int device = -1;
        cudaGetDevice(&device);
        andes::print_occupancy_header(device);
        andes::occ_summary_state() = andes::OccSummary{};   // fresh summary for this report
        constexpr int BS = (int)my_type::ExecutorBlockSize;
        // Generic executor work kernels — is_generic=true selects the "restructure
        // to the typed fast path" advice when they're register/occupancy-bound.
        andes::report_kernel("process_tasks_kernel",
                             &process_tasks_kernel<my_type>,        BS, h.smem_bytes, device, true, true);
        andes::report_kernel("process_tasks_kernel_single",
                             &process_tasks_kernel_single<my_type>, BS, h.smem_bytes, device, true, true);
        andes::report_kernel("process_single_task_kernel",
                             &process_single_task_kernel<my_type>,  BS, h.smem_bytes, device, true, true);
        // Controller kernel: low occupancy is by design (a few dispatch blocks) —
        // advise=false suppresses a spurious low-occupancy note for it.
        andes::report_kernel("executor_main_kernel",
                             &executor_main_kernel<my_type, Task>,   128, 0,          device, false, false);

        // Typed fast-path kernels captured at their launch site this run.
        // Sum the per-config block-cycles first so each row can show its share
        // of typed GPU-time (a work proxy for "which stage costs the most").
        unsigned long long typed_total_cyc = 0ULL;
        for (int i = 0; i < my_type::STATS_MAX_TYPED; ++i)
            if (h.stats_typed_key[i] != 0ULL) typed_total_cyc += h.stats_typed_cycles[i];
        bool any_typed = false;
        for (int i = 0; i < my_type::STATS_MAX_TYPED; ++i) {
            if (h.stats_typed_key[i] == 0ULL) continue;
            if (!any_typed) { printf("  --- typed flow kernels (launched this run) ---\n"); any_typed = true; }
            unsigned long long key = h.stats_typed_key[i];
            unsigned kind  = (unsigned)((key >> 40) & 0xFFULL) - 1u;
            unsigned block = (unsigned)((key >> 24) & 0xFFFFULL);
            unsigned smem  = (unsigned)(key & 0xFFFFFFULL);
            const char* name = (kind == TYPED_KIND_REDUCE)          ? "typed_reduce_kernel"
                             : (kind == TYPED_KIND_CLOSE_BLOCKWISE) ? "typed_run_close_blockwise"
                             : (kind == TYPED_KIND_CLOSE_GRIDSTRIDE)? "typed_run_kernel (close)"
                             : "typed_kernel";
            andes::print_occupancy_row_raw(name, (int)h.stats_typed_regs[i],
                                           h.stats_typed_spill[i], h.stats_typed_static_smem[i],
                                           smem, (int)h.stats_typed_blocks_sm[i],
                                           (int)h.stats_typed_blocks_possible[i], (int)block,
                                           h.stats_typed_launches[i], device,
                                           (int)h.stats_typed_smem_used[i],
                                           h.stats_typed_cycles[i], typed_total_cyc);
        }
        andes::print_occ_summary();   // one-line health verdict / warning count
        andes::print_occupancy_footer();
    }

    // Per-fused-group flow report. For each "block of tasks" (fused group) of
    // each submitted flow, name the kernel it dispatches (determined statically
    // at submit from the holder chain) and attach that kernel's occupancy —
    // typed kernels from the device capture (matched by kind + launch block),
    // generic groups from a host query of process_tasks_kernel. This ties the
    // occupancy numbers to the exact stage of the user's flow that produced them.
    __host__ static void print_flow_groups(const my_type& h) {
        auto& reg = andes::FlowStatsRegistry::instance();
        if (reg.empty()) return;

        int device = -1; cudaGetDevice(&device);
        cudaDeviceProp prop;
        int max_threads_sm = (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
                                 ? prop.maxThreadsPerMultiProcessor : 0;

        // Typed GPU-cycle total (work proxy) for per-group time attribution.
        unsigned long long typed_total_cyc = 0ULL;
        for (int i = 0; i < my_type::STATS_MAX_TYPED; ++i)
            if (h.stats_typed_key[i] != 0ULL) typed_total_cyc += h.stats_typed_cycles[i];

        printf("\n=== Andes Flows (submitted since last launch) ===\n");
        const auto& flows = reg.flows();
        for (size_t fi = 0; fi < flows.size(); ++fi) {
            printf("  Flow #%zu:\n", fi);
            const auto& groups = flows[fi].groups;
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                const auto& g = groups[gi];
                const char* kname = "process_tasks_kernel";
                int regs = 0, blocks_sm = 0, possible = 0, bsize = (int)my_type::ExecutorBlockSize;
                int smem_used_g = -1; unsigned long long cyc_g = 0ULL;   // runtime evidence (typed only)
                unsigned spill = 0, stat_smem = 0, dyn_smem = h.smem_bytes;
                float occ = 0.f;
                bool found = false;

                if (g.kernel_kind == (int)andes::ChainKernelKind::Generic) {
                    andes::KernelOccupancy o = andes::analyze_kernel(
                        &process_tasks_kernel<my_type>, (int)my_type::ExecutorBlockSize,
                        h.smem_bytes, device);
                    if (o.ok) {
                        regs = o.num_regs; spill = (unsigned)o.local_smem;
                        stat_smem = (unsigned)o.static_smem; dyn_smem = (unsigned)o.dyn_smem;
                        blocks_sm = o.active_blocks; possible = o.possible_blocks;
                        bsize = (int)my_type::ExecutorBlockSize;
                        occ = o.occupancy * 100.f; found = true;
                    }
                } else {
                    // Typed group: match a captured row by kind + launch block.
                    for (int i = 0; i < my_type::STATS_MAX_TYPED; ++i) {
                        if (h.stats_typed_key[i] == 0ULL) continue;
                        unsigned long long key = h.stats_typed_key[i];
                        unsigned dkind = (unsigned)((key >> 40) & 0xFFULL) - 1u;
                        unsigned dblock = (unsigned)((key >> 24) & 0xFFFFULL);
                        unsigned dsmem = (unsigned)(key & 0xFFFFFFULL);
                        bool kmatch =
                            (g.kernel_kind == (int)andes::ChainKernelKind::TypedReduce && dkind == TYPED_KIND_REDUCE) ||
                            (g.kernel_kind == (int)andes::ChainKernelKind::TypedClose &&
                             (dkind == TYPED_KIND_CLOSE_BLOCKWISE || dkind == TYPED_KIND_CLOSE_GRIDSTRIDE));
                        if (kmatch && dblock == g.launch_block) {
                            regs = (int)h.stats_typed_regs[i]; spill = h.stats_typed_spill[i];
                            stat_smem = h.stats_typed_static_smem[i]; dyn_smem = dsmem;
                            blocks_sm = (int)h.stats_typed_blocks_sm[i];
                            possible = (int)h.stats_typed_blocks_possible[i]; bsize = (int)dblock;
                            smem_used_g = (int)h.stats_typed_smem_used[i]; cyc_g = h.stats_typed_cycles[i];
                            occ = max_threads_sm ? (float)(blocks_sm * (int)dblock) / (float)max_threads_sm * 100.f : 0.f;
                            kname = (dkind == TYPED_KIND_REDUCE)          ? "typed_reduce_kernel"
                                  : (dkind == TYPED_KIND_CLOSE_BLOCKWISE) ? "typed_run_close_blockwise"
                                  :                                         "typed_run_kernel (close)";
                            found = true; break;
                        }
                    }
                    if (!found)
                        kname = (g.kernel_kind == (int)andes::ChainKernelKind::TypedReduce)
                                    ? "typed_reduce_kernel" : "typed_run_close_*";
                }

                if (found) {
                    (void)occ;  // superseded by the verdict's CDP-aware occupancy
                    // achieved = CDP-measured (the static blk/SM above can't see the
                    // CDP dynamic-smem penalty); possible = reg/blocksize max @0 smem.
                    andes::OccVerdict v = andes::occ_verdict(blocks_sm, possible, bsize, dyn_smem, device);
                    char cyc_col[24] = "";
                    if (typed_total_cyc > 0 && cyc_g > 0)
                        snprintf(cyc_col, sizeof(cyc_col), ", %.0f%% cyc",
                                 100.0 * (double)cyc_g / (double)typed_total_cyc);
                    printf("    Group %zu  %-26s block=%u  %d regs, %u spill, %u+%u B smem, "
                           "%d/%d blk/SM (ach/poss), %.1f%% occ%s\n",
                           gi, kname, g.launch_block, regs, spill, stat_smem, dyn_smem,
                           v.achieved, v.possible, v.occ_pct, cyc_col);
                    bool is_generic = (g.kernel_kind == (int)andes::ChainKernelKind::Generic);
                    andes::print_occ_advice(v, regs, (size_t)spill, dyn_smem, is_generic,
                                            /*advise=*/true, kname, smem_used_g);
                } else {
                    printf("    Group %zu  %-26s block=%u  (not launched this run)\n",
                           gi, kname, g.launch_block);
                }
                printf("%s", g.holders.c_str());
            }
        }
        printf("=================================================\n");
    }

    __host__ static void dump_stats(my_type* device_executor, const char* filename) {
        my_type h;
        cudaMemcpy(&h, device_executor, sizeof(my_type), cudaMemcpyDeviceToHost);
        
        FILE* f = fopen(filename, "w");
        if (!f) {
            printf("ERROR: Could not open %s for writing\n", filename);
            return;
        }
        
        // Header
        fprintf(f, "round,tasks,clocks,alloc_segments,deferred_frees\n");

        uint32_t n_rounds = (uint32_t)h.stats_rounds;
        if (n_rounds > ANDES_STATS_MAX_ROUNDS) n_rounds = ANDES_STATS_MAX_ROUNDS;

        for (uint32_t i = 0; i < n_rounds; i++) {
            fprintf(f, "%u,%llu,%llu,%llu,%llu\n", i,
                    h.stats_round_tasks[i], h.stats_round_clock[i],
                    h.stats_round_alloc_segments[i], h.stats_round_deferred_frees[i]);
        }
        
        fclose(f);
        printf("Andes stats dumped to %s (%u rounds)\n", filename, n_rounds);
    }

    __host__ static void reset_stats(my_type* device_executor) {
        unsigned long long zero = 0;
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_cdp_launches), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_rounds), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_total_tasks), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_total_deferred_frees), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_tasks), 0, sizeof(((my_type*)0)->stats_round_tasks));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_clock), 0, sizeof(((my_type*)0)->stats_round_clock));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_alloc_segments), 0, sizeof(((my_type*)0)->stats_round_alloc_segments));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_deferred_frees), 0, sizeof(((my_type*)0)->stats_round_deferred_frees));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_segs_per_tree), 0, sizeof(((my_type*)0)->stats_round_segs_per_tree));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_key), 0, sizeof(((my_type*)0)->stats_typed_key));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_regs), 0, sizeof(((my_type*)0)->stats_typed_regs));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_spill), 0, sizeof(((my_type*)0)->stats_typed_spill));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_static_smem), 0, sizeof(((my_type*)0)->stats_typed_static_smem));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_blocks_sm), 0, sizeof(((my_type*)0)->stats_typed_blocks_sm));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_blocks_possible), 0, sizeof(((my_type*)0)->stats_typed_blocks_possible));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_smem_used), 0, sizeof(((my_type*)0)->stats_typed_smem_used));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_cycles), 0, sizeof(((my_type*)0)->stats_typed_cycles));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_typed_launches), 0, sizeof(((my_type*)0)->stats_typed_launches));
        // Drop the host-side flow-structure registry so the next launch starts fresh.
        andes::FlowStatsRegistry::instance().clear();
    }
#endif

    // counts the # of tasks that are active.
    // this does not count the # of threads per task.
    __device__ uint64_t get_n_live_tasks(uint32_t round, uint32_t queue_id){

        return queues[(round + 2) % 3].get_queue_n_tasks(queue_id);

    }

    //return the task belonging to a thread issued in this round.
    __device__ Task get_task(uint32_t round, uint32_t queue_id, uint64_t task_id){

        return queues[(round + 2) % 3].read_task_by_task_id(queue_id, task_id);

    }

    //place into the next queue.
    __device__ void submit(Task task, uint32_t round){

        assert(task != nullptr);

        uint32_t submission_queue = round % 3;
        
        // Account for block_size when selecting queue
        uint64_t total_threads = (uint64_t)task->n_threads_in_task * task->block_size;
        queues[submission_queue].enqueue(task, total_threads);
        note_seed_run_queued();

    }

#if ANDES_LAZY_SEED
    __device__ __forceinline__ void note_seed_run_queued() {
        if (*reinterpret_cast<volatile unsigned int*>(&seed_run_active)) seed_run_queued = 1u;
    }
    /// Run-mode seed (one thread, before Group 0 runs): open round 2's inline-launch
    /// slot -- the seed runs Group 0 as round 2, whose submits land in round 0's queue.
    __device__ void seed_run_begin() {
        seed_run_queued = 0u;
        seed_run_active = 1u;
#ifndef ANDES_LAZY_NO_INLINE
        inline_launch_used[2] = 0u;
#endif
        __threadfence();
    }
    /// Run-mode seed (one thread, after Group 0): start the round-0 controller if any
    /// work was queued/deferred (or `force`), else end the run with this grid tree.
    /// A tail launch runs after this grid tree, incl. an inline-launched typed child.
    __device__ void seed_run_end(bool force) {
        __threadfence();
        seed_run_active = 0u;
        ANDES_DBG_EV(5, ((unsigned long long)force << 40) | ((unsigned long long)*reinterpret_cast<volatile unsigned int*>(&seed_run_queued) << 32) | (holder_queue.get_active_n_tasks() & 0xffffffffull));
        if (force || *reinterpret_cast<volatile unsigned int*>(&seed_run_queued)) {
            executor_main_kernel<my_type, Task><<<1, 128, 0, cudaStreamTailLaunch>>>(this, 0u);
        } else {
            for (int i = 0; i < 3; i++) inline_launch_used[i] = INLINE_LAUNCH_CLOSED;
        }
    }
#else
    __device__ __forceinline__ void note_seed_run_queued() {}
#endif


    static constexpr unsigned int INLINE_LAUNCH_CLOSED = 0x40000000u;

    __device__ bool try_take_inline_launch(uint32_t round){
        return atomicAdd(&inline_launch_used[round % 3], 1u) < (unsigned int)ANDES_INLINE_SPAWN_BUDGET;
    }

    //place into defer queue.
    __device__ void defer(Task task, const char* fp_file = __builtin_FILE(), int fp_line = __builtin_LINE()){
#ifdef ANDES_FLOW_PROFILE
        if (::andes::fprof::in_launch()) { ::andes::fprof::count(::andes::fprof::K_DEFER); ::andes::fprof::site_add(::andes::fprof::defer_sites, fp_file, fp_line, 0); }
#endif
        (void)fp_file; (void)fp_line;

        holder_queue.enqueue_to_active_queue(task);
        note_seed_run_queued();

    }  

    // Defer freeing `allocation` until the end of round R + rounds_remaining,
    // where R is the round defer_free was called in.
    //
    // rounds_remaining == 0 (default): freed at end of THIS round, exactly
    //                                  the historical semantics every caller
    //                                  relies on (per-leaf LocalVector,
    //                                  ConcurrentVector directory chunks, etc.).
    // rounds_remaining >  0           : the counter is encoded in the low 4 bits
    //                                  of the pointer and decremented each round
    //                                  by drain_free_queue. Max 15.
    //
    // Requires `allocation` to be 16-byte aligned (gallatin guarantees this
    // for every allocation it hands out).
    __device__ void defer_free(void * allocation, uint32_t rounds_remaining = 0){

        andes_assert(rounds_remaining < 16u,
                     "defer_free: rounds_remaining must be < 16 (got ",
                     rounds_remaining, "); bump encoding if more delay is needed\n");
        andes_assert((reinterpret_cast<uint64_t>(allocation) & 0xFULL) == 0u,
                     "defer_free: allocation is not 16-byte aligned (",
                     allocation, "); low 4 bits collide with rounds_remaining counter\n");

        uint64_t encoded = reinterpret_cast<uint64_t>(allocation)
                         | static_cast<uint64_t>(rounds_remaining);
        free_queue.enqueue_to_active_queue(reinterpret_cast<Task>(encoded));
        note_seed_run_queued();

    }

    // True when nothing is queued for round+1 and no deferred task or free is
    // pending (see the final-round elision in executor_main_kernel).
    __device__ bool queue_has_next_round_work(uint32_t round, uint32_t q){
        return queues[round % 3].get_queue_n_tasks(q) != 0;
    }
    __device__ bool deferred_queues_empty(){
        return holder_queue.get_active_n_tasks() == 0 && free_queue.get_active_n_tasks() == 0;
    }
    __device__ bool next_round_is_empty(uint32_t round){
        for (uint32_t q = 0; q < n_queues; q++) {
            if (queues[round % 3].get_queue_n_tasks(q) != 0) return false;
        }
        return holder_queue.get_active_n_tasks() == 0 && free_queue.get_active_n_tasks() == 0;
    }

    __device__ uint64_t get_deferred_tasks_count(){

        return holder_queue.get_active_n_tasks();

    }

    __device__ uint64_t get_deferred_frees_count(){

        return free_queue.get_active_n_tasks();

    }

    __device__ smemAllocType init_allocator(uint32_t * smem, uint32_t smem_bytes){
        return smemAllocType(smem, smem_bytes);
    }

    //called at the end to bulk submit.
    //one thread is the caller.
    __device__ void submit_smem_batched_tasks(uint32_t round, smemAllocType * allocator){

        uint32_t submission_queue = round % 3;

        queues[submission_queue].submit_bulk(allocator);
        note_seed_run_queued();

    }

    __device__ uint64_t get_n_clean_tasks(uint32_t round, uint32_t queue_id){
        //# of tasks is unchanged after execution round
        // we reread this to know how much memory to release
        return queues[(round+1)%3].get_queue_n_tasks(queue_id);
    }

    //queues *must* enqueue contiguous memory
    // we clear queue by setting n_tasks to 0
    // AND zeroing out associated memory.
    __device__ uint64_t reset_queue(uint32_t round, uint32_t queue_id){
        return queues[(round+1)%3].reset_queue(queue_id);
    }

    __device__ void queue_reset_block(uint32_t round, uint32_t queue_id, uint64_t block_index){
        return queues[(round+1)%3].reset_queue_block(queue_id, block_index);
    }

    //return the task belonging to a thread issued in this round.
    __device__ Task get_reset_task(uint32_t round, uint32_t queue_id, uint64_t task_id){

        return queues[(round + 1) % 3].read_task_by_task_id(queue_id, task_id);

    }

    __device__ uint64_t slots_per_block(){
        return memory_pool->slots_per_block;
    }

    // __device__ void queue_free_block(uint32_t round, uint32_t queue_id, uint64_t block_id){
    //     //# of tasks is unchanged after execution round
    //     // we reread this to know how much memory to release
    //     queues[(round+2)%3].release_queue_block(queue_id, block_id);
    // }

    //for now, implicitly blocking
    //launching in 0 is always safe and fun.
    /// Run all submitted work to completion (= launch_tasks_async(); wait();).
    __host__ void launch_tasks(){
        launch_tasks_async();
        wait();
    }

#ifdef ANDES_FLOW_PROFILE
    static std::chrono::steady_clock::time_point& fprof_launch_t0() { static std::chrono::steady_clock::time_point t; return t; }
#endif
    /// Start running the submitted work without blocking the host. Consecutive
    /// submit()/launch_tasks_async() calls queue on the default stream (each run's
    /// seeds start after the previous run's whole grid tree); call wait() before
    /// reading results.
    __host__ void launch_tasks_async(){
#ifdef ANDES_FLOW_PROFILE
        ::andes::fprof::init_once();
        auto _fp_t0 = std::chrono::steady_clock::now();
#endif
#if ANDES_LAZY_SEED
        // Seeds deferred by submit() (utils/lazy_seed.cuh): issue them in order; the
        // last one drives the run (and starts the controller only when needed).
        auto& pend = lazy_seed::pending(this);
        if (!pend.empty()) {
            for (size_t i = 0; i + 1 < pend.size(); ++i) pend[i](0u);
            pend.back()(pend.size() > 1 ? 2u : 1u);
            pend.clear();
            pdl::last_launch_was_seed() = false;
#ifdef ANDES_FLOW_PROFILE
            fprof_launch_t0() = _fp_t0;
#endif
            return;
        }
#endif
        // Round 0 is programmatically dependent on a preceding seed kernel (see
        // utils/pdl.cuh): its launch overlaps the seed; it waits before reading state.
        pdl::launch(executor_main_kernel<my_type, Task>, dim3(1), dim3(128), this, 0u);
        pdl::last_launch_was_seed() = false;
#ifdef ANDES_FLOW_PROFILE
        fprof_launch_t0() = _fp_t0;      // host static: the executor object itself lives in device memory
#endif
    }

    /// Issue seeds that submit() deferred (ANDES_LAZY_SEED) as plain seed kernels,
    /// for code that drives executor_main_kernel itself instead of launch_tasks().
    __host__ void flush_pending_seeds(){
#if ANDES_LAZY_SEED
        auto& pend = lazy_seed::pending(this);
        for (auto& f : pend) f(0u);
        pend.clear();
#endif
    }

    /// Blocks until the run started by launch_tasks_async() has drained, then
    /// finalizes result handles (get()/try_get() are valid after this returns).
    __host__ void wait(){
        // Finalize any tracked handle whose device future the kernel never
        // wrote — flip was_skipped=true so the host can distinguish "kernel
        // ran with no terminal reached" from "kernel hasn't run yet". One
        // asynchronous kernel queued behind the run (no per-handle blocking
        // copies); the synchronize below covers it.
        ActiveHandleManager::instance().finalize_all();
        cudaDeviceSynchronize();
#ifdef ANDES_FLOW_PROFILE
        double _fp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fprof_launch_t0()).count();
#endif
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Executor launch error: %s\n", cudaGetErrorString(err));
        }

        // Clear handles after tasks complete (finalized above)
        ActiveHandleManager::instance().clear();
        frontier_warn::check_and_clear();   // one warning if a frontier outgrew its capacity

#ifdef ANDES_STATS
        if (!::andes::fprof::quiet()) print_stats(this);
        reset_stats(this);
#endif
#ifdef ANDES_FLOW_PROFILE
        ::andes::fprof::after_launch(_fp_us);
#endif
    }

    __device__ bool verify_clean(){
        // Hook for future debug-mode cleanup invariants. Returns true
        // unconditionally today; do NOT add a printf here — this fires
        // from inside andes_assert at every controller-kernel cleanup
        // round, which under Debug + a stress test (Bug11) means
        // hundreds of thousands of lines of pure noise.
        return true;
    }


    
};

} // namespace andes

#endif // andes_TASK_CUH
