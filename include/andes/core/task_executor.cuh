#ifndef ANDES_TASK_EXECUTOR
#define ANDES_TASK_EXECUTOR

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <chrono>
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
#include <gpu_error/log.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/core/holder_queue.cuh>


#ifndef EXECUTOR_SMEM_SIZE_DEFAULT
#define EXECUTOR_SMEM_SIZE_DEFAULT 8192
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

#ifndef ANDES_REDUCE_USE_TREE
#define ANDES_REDUCE_USE_TREE 1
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

    task->run(allocator, round, logical_tid, block_id);
    
    // Don't free here - will be freed in cleanup phase
    
    //ensure children are synchronized.
    //__threadfence();
    __threadfence();

}

//clear tasks - memory needs to be wiped before next kernel reset.
template <typename Executor>
__global__ void clean_tasks_kernel(Executor * executor, uint32_t round, uint32_t queue_id, uint64_t n_blocks, uint64_t n_tasks){

    __threadfence();

    uint64_t block_id = blockIdx.x;

    andes_assert(block_id < n_blocks, "Assigning block ID ", block_id, " when only ", n_blocks, " worker blocks exist\n");

    uint32_t local_tid = threadIdx.x;

    uint32_t slots_per_block = executor->slots_per_block();
    for (uint32_t i = local_tid; i < slots_per_block; i+= blockDim.x){

        uint64_t task_id = block_id*slots_per_block+i;

        if (task_id < n_tasks){

            auto task = executor->get_reset_task(round, queue_id, task_id);

            andes_assert(task != nullptr,
                         "clean_tasks_kernel: get_reset_task returned nullptr (round=", round,
                         ", queue_id=", queue_id, ", task_id=", task_id,
                         "/", n_tasks, "); queue likely corrupted\n");

            andes::global_free(task);

        }

    }

    //ensure kernel closure.
    __syncthreads();

    if (local_tid == 0){
        executor->queue_reset_block(round, queue_id, block_id);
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
    __threadfence();
    uint64_t tid = gpu_error::get_tid();
    if (tid >= n_tasks) return;

    auto task = executor->holder_queue.read_active_task_by_task_id(tid);
    task->cancel_chain();
    andes::global_free(task);

    if (tid == 0){
        uint32_t active = executor->holder_queue.get_active_queue();
        executor->holder_queue.reset_queue(active);
    }
    executor->holder_queue.reset_queue_block(executor->holder_queue.get_active_queue(), tid);
    __threadfence();
}


template <typename Executor>
__global__ void swap_and_drain_holder_queues(Executor * executor, uint64_t active_queue_n_blocks, uint32_t active_queue, uint32_t round){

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
            andes::global_free(task);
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


//signal a drain of the holder queue system.
// host cleanup calls this kernel.
//pull from active queue and either 
// 1) reenqueue into executor.
// 2) defer to the next iteration of the holder.
template <typename Executor>
__global__ void drain_free_queue(Executor * executor, uint64_t active_queue_n_tasks, uint64_t active_queue_n_blocks, uint32_t round){

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_tasks) return;

    uint32_t active_queue = executor->free_queue.get_active_queue();

    //printf("Reading active queue as %u\n", active_queue);

    void * allocation = (void *) executor->free_queue.read_active_task_by_task_id(tid);

    andes::global_free(allocation);

    if (tid == 0) {
        swap_and_drain_free_queues<Executor><<<(active_queue_n_blocks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, active_queue_n_blocks, active_queue, round);
    }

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
            task->run(allocator, round, lt, block_rank);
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
    if (threadIdx.x != 0) return;

    uint64_t batch_end = task_offset + ANDES_LARGE_TASK_DISPATCH_BATCH;
    if (batch_end > total_tasks) batch_end = total_tasks;

    for (uint64_t task_id = task_offset; task_id < batch_end; task_id++) {
        auto task = executor->get_task(round, queue_id, task_id);
        andes_assert(task != nullptr, "dispatch_large_tasks_kernel: null task at id ", task_id, "\n");

        if (ANDES_ONE_TASK_KERNEL && task->run_direct != nullptr) {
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

    __threadfence();

    __shared__ int live_kernel_launches;
#ifdef ANDES_STATS
    __shared__ unsigned long long round_task_count;
    __shared__ long long round_start_clock;
#endif

    live_kernel_launches = 0;
#ifdef ANDES_STATS
    round_task_count = 0;
    round_start_clock = clock64();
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

#ifdef ANDES_STATS
        if (n_tasks_in_round > 0) {
            atomicAdd(&round_task_count, (unsigned long long)n_tasks_in_round);
        }
#endif

        if (n_tasks_in_round == 1 && my_queue_threads_per_task > Executor::ExecutorBlockSize && ANDES_ONE_TASK_KERNEL){

            auto task = executor->get_task(round, queue_id, 0);

            if (task->run_direct != nullptr) {

                uint64_t n_logical_tasks = task->n_threads_in_task;
                uint32_t bs = task->block_size;

                uint32_t tasks_per_cuda_block = Executor::ExecutorBlockSize / bs;
                if (tasks_per_cuda_block == 0) tasks_per_cuda_block = 1;
                uint64_t total_blocks_needed = (n_logical_tasks + tasks_per_cuda_block - 1) / tasks_per_cuda_block;

                if (task->fast_reduce) {
                    uint32_t launch_smem = executor->smem_bytes;
                    task->launch_custom_kernel((void*)executor, round, n_logical_tasks, (uint32_t)total_blocks_needed, launch_smem);
                    ANDES_STATS_INC(stats_cdp_launches);
                    live_kernel_launches = 1;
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
            ANDES_STATS_INC(stats_cdp_launches);
            live_kernel_launches = 1;

        }


    } else if (task_type == 1) {

        //cleanup is super cheap
        // just set queue ID to 0!
        uint64_t n_tasks_in_queue = executor->reset_queue(round, queue_id);

        if (n_tasks_in_queue != 0){

            uint64_t n_blocks = (n_tasks_in_queue-1)/executor->slots_per_block()+1;

            clean_tasks_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, 0, cudaStreamFireAndForget>>>(executor, round, queue_id, n_blocks, n_tasks_in_queue);
            ANDES_STATS_INC(stats_cdp_launches);
 
        }


    } else {
        //one thread releases free queue
        andes_assert(task_type == 2 && queue_id == 0, "Bad thread selector admitted task type ", task_type, " with queue_id ", queue_id, " TID ", gpu_error::get_tid(), "\n");

        uint64_t deferred_frees = executor->get_deferred_frees_count();

        if (deferred_frees != 0){

            // This used to printf "Freeing %lu deferred allocations in
            // round %u". Removed — it fires once per round under Debug
            // for every executor, which means hundreds of thousands of
            // lines from stress tests like Bug11LegacyReducerStress
            // and adds zero diagnostic value over the deferred-free
            // counter itself.

            uint64_t n_deferred_blocks = (deferred_frees-1)/executor->slots_per_block()+1;

            drain_free_queue<Executor><<<(deferred_frees-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, deferred_frees, n_deferred_blocks, round);


        }


    }

    __syncthreads();
    //children must be done.
    //__threadfence();

#ifdef ANDES_STATS
    if (tid == 0) {
        uint32_t slot = round % ANDES_STATS_MAX_ROUNDS;
        executor->stats_round_tasks[slot] = round_task_count;
        executor->stats_round_clock[slot] = (unsigned long long)(clock64() - round_start_clock);
        atomicAdd(&executor->stats_total_tasks, round_task_count);
        
        // Count gallatin segments in use
        auto* alloc = andes::global_gallatin_singleton::instance();
        if (alloc != nullptr) {
            uint64_t n_segs = alloc->table->num_segments;
            uint64_t active = 0;
            for (uint64_t s = 0; s < n_segs; s++) {
                if (alloc->table->active_counts[s] != -1) {
                    active++;
                }
            }
            executor->stats_round_alloc_segments[slot] = active;
        }
    }
    __syncthreads();
#endif

    if (tid == 0){

        if (live_kernel_launches){
            //relaunch!
            executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);
        } else {
            //global cleanup (if there is any.)

            uint64_t deferred_tasks = executor->get_deferred_tasks_count();

            if (deferred_tasks != 0){

                //printf("Holder Queue processing %lu deferred_tasks\n", deferred_tasks);

                uint64_t n_deferred_blocks = (deferred_tasks-1)/executor->slots_per_block()+1;

                drain_holder_queue<Executor><<<(deferred_tasks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, deferred_tasks, n_deferred_blocks, round);

                executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);

            } else {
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

    using MultiQueueType = MultiQueue<Task>;

    using smemAllocType = smem_allocator;

    using HolderQueueType = HolderQueue<Task>;

    using FreeQueueType = HolderQueue<Task, true>;

    static constexpr uint32_t ExecutorBlockSize = executorBlockSize;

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

#ifdef ANDES_STATS
    unsigned long long stats_cdp_launches;
    unsigned long long stats_rounds;
    unsigned long long stats_total_tasks;
    // Per-round ring buffer
    unsigned long long stats_round_tasks[ANDES_STATS_MAX_ROUNDS];
    unsigned long long stats_round_clock[ANDES_STATS_MAX_ROUNDS];
    unsigned long long stats_round_alloc_segments[ANDES_STATS_MAX_ROUNDS];  // gallatin segments in use
#endif

    __device__ uint32_t max_blocks() const { return num_sms * 32; }

    /**
     * @brief Fluent builder for Executor — named-parameter alternative to generate_on_device().
     *
     * Replaces raw positional args with self-documenting setters:
     * @code
     * auto exec = Executor::builder()
     *     .max_threads_per_task(1024)   // power of 2; covers tasks up to that block size
     *     .tasks_per_queue(1'000'000)   // capacity per task-size bucket
     *     .pool_capacity(10'000'000)    // total task slots in the device memory pool
     *     .build();
     * @endcode
     *
     * All setters return *this so they chain. Defaults are reasonable for medium-scale
     * pipelines; override what you need. `generate_on_device(...)` still works for
     * direct positional construction.
     */
    struct Builder {
        // Defaults — sensible medium-scale settings.
        uint32_t n_queues_         = 11;          // max_threads_per_task = 2^10 = 1024
        uint32_t tasks_per_queue_  = 1'000'000;
        uint64_t pool_blocks_      = 10'000;
        uint64_t slots_per_block_  = 1024;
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

    __host__ static my_type * generate_on_device(uint32_t ext_n_queues, uint32_t tasks_per_queue, uint64_t blocks_in_pool, uint64_t slots_per_block, uint32_t ext_smem_bytes = EXECUTOR_SMEM_SIZE_DEFAULT){

        my_type * host_version = gpu_error::get_host_version();

        host_version->memory_pool = andesMemPool<Task>::generate_on_device(blocks_in_pool, slots_per_block);

        for (uint i = 0; i < 3; i++){
            host_version->queues[i].populate_internally(ext_n_queues, tasks_per_queue, host_version->memory_pool);
        }

        host_version->n_queues = ext_n_queues;

        host_version->smem_bytes = ext_smem_bytes;

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
        host_version->num_sms = (uint32_t)sm_count;

#ifdef ANDES_STATS
        host_version->stats_cdp_launches = 0;
        host_version->stats_rounds = 0;
        host_version->stats_total_tasks = 0;
        memset(host_version->stats_round_tasks, 0, sizeof(host_version->stats_round_tasks));
        memset(host_version->stats_round_clock, 0, sizeof(host_version->stats_round_clock));
        memset(host_version->stats_round_alloc_segments, 0, sizeof(host_version->stats_round_alloc_segments));
#endif

        host_version->holder_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        host_version->free_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        auto* device_version = gpu_error::move_to_device(host_version);
        scoped_runtime::register_executor(device_version);
        return device_version;

    }

    __host__ static void free_on_device(my_type * device_version){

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
        
        printf("\n=== Andes Stats ===\n");
        printf("  Executor rounds      : %llu\n", h.stats_rounds);
        printf("  CDP2 kernel launches : %llu\n", h.stats_cdp_launches);
        printf("  Total tasks issued   : %llu\n", h.stats_total_tasks);
        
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
                printf("    Round %4u: %8llu tasks, %12llu clocks, %6llu alloc segments\n",
                       i, h.stats_round_tasks[i], h.stats_round_clock[i], h.stats_round_alloc_segments[i]);
            }
        }
        
        printf("===================\n");
        
        // Print Gallatin allocator stats
        andes::print_global_stats();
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
        fprintf(f, "round,tasks,clocks,alloc_segments\n");
        
        uint32_t n_rounds = (uint32_t)h.stats_rounds;
        if (n_rounds > ANDES_STATS_MAX_ROUNDS) n_rounds = ANDES_STATS_MAX_ROUNDS;
        
        for (uint32_t i = 0; i < n_rounds; i++) {
            fprintf(f, "%u,%llu,%llu,%llu\n", i, h.stats_round_tasks[i], h.stats_round_clock[i], h.stats_round_alloc_segments[i]);
        }
        
        fclose(f);
        printf("Andes stats dumped to %s (%u rounds)\n", filename, n_rounds);
    }

    __host__ static void reset_stats(my_type* device_executor) {
        unsigned long long zero = 0;
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_cdp_launches), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_rounds), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offsetof(my_type, stats_total_tasks), &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_tasks), 0, sizeof(((my_type*)0)->stats_round_tasks));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_clock), 0, sizeof(((my_type*)0)->stats_round_clock));
        cudaMemset((char*)device_executor + offsetof(my_type, stats_round_alloc_segments), 0, sizeof(((my_type*)0)->stats_round_alloc_segments));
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

    }

    //place into defer queue.
    __device__ void defer(Task task){

        holder_queue.enqueue_to_active_queue(task);

    }  

    __device__ void defer_free(void * allocation){

        free_queue.enqueue_to_active_queue((Task) allocation);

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
    __host__ void launch_tasks(){

#ifdef ANDES_AUTOTUNE
        auto autotune_start = std::chrono::high_resolution_clock::now();
#endif

        executor_main_kernel<my_type, Task><<<1,128>>>(this, 0);

        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Executor launch error: %s\n", cudaGetErrorString(err));
        }

        // Finalize any tracked handle whose device future the kernel never
        // wrote — flip was_skipped=true so the host can distinguish "kernel
        // ran with no terminal reached" from "kernel hasn't run yet". Done
        // before clear() so we walk the still-populated list.
        ActiveHandleManager::instance().finalize_all();

        // Clear handles after tasks complete
        ActiveHandleManager::instance().clear();

#ifdef ANDES_AUTOTUNE
        auto autotune_end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(autotune_end - autotune_start).count();
        printf("ANDES_AUTOTUNE_TIME_MS %.4f\n", ms);
#endif

#ifdef ANDES_STATS
        print_stats(this);
        reset_stats(this);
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
