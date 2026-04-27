#ifndef ANDES_TASK_EXECUTOR
#define ANDES_TASK_EXECUTOR

#include <cuda.h>
#include <cuda_runtime_api.h>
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
#include <andes/core/holder_queue.cuh>
#include <andes/core/host_queue.cuh>


#ifndef EXECUTOR_SMEM_SIZE_DEFAULT
#define EXECUTOR_SMEM_SIZE_DEFAULT 8192
#endif

#ifndef ANDES_ONE_TASK_KERNEL
#define ANDES_ONE_TASK_KERNEL 0
#endif

#ifndef ANDES_REDUCE_USE_TREE
#define ANDES_REDUCE_USE_TREE 1
#endif

#ifdef ANDES_STATS
// stats fields are in the Executor class; ANDES_STATS_INC defined in andes_stats.cuh
#endif

namespace andes {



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

    // andes_assert(tid < n_tasks * queue_threads_per_task, "Thread ", tid, " exceeds expected range ", n_tasks * queue_threads_per_task, "\n");

    andes_assert(tid < n_tasks * queue_threads_per_task, "Bad tid\n");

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

            andes_assert(task != nullptr, "Bad task in cleanup\n");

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




template <typename Executor>
__global__ void swap_and_drain_holder_queues(Executor * executor, uint64_t active_queue_n_blocks, uint32_t active_queue, uint32_t round){

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_blocks) return;

    if (tid == 0){
        andes_assert(executor->holder_queue.assert_tasks_drained(), "Design Bug: Holder Queue must drain at least one task when drain is called\n");
        executor->holder_queue.switch_active_queue();
        // Reset the old active queue (now passive) task count
        executor->holder_queue.reset_queue(active_queue);
    }

    //holder queue does not free these tasks - eventually they move to the executor
    executor->holder_queue.reset_queue_block(active_queue, tid);

    __threadfence();

}


//signal a drain of the holder queue system.
// host cleanup calls this kernel.
//pull from active queue and either 
// 1) reenqueue into executor.
// 2) defer to the next iteration of the holder.
template <typename Executor>
__global__ void drain_holder_queue(Executor * executor, uint64_t active_queue_n_tasks, uint64_t active_queue_n_blocks, uint32_t round){

    __threadfence();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= active_queue_n_tasks) return;

    uint32_t active_queue = executor->holder_queue.get_active_queue();

    //printf("Reading active queue as %u\n", active_queue);

    auto task = executor->holder_queue.read_active_task_by_task_id(tid);

    bool is_ready = task->ready();
    //printf("drain_holder_queue: task %p ready=%d\n", task, is_ready);

    if (is_ready){
        // If task is on host memory, copy back to device before submitting
        if (andes::is_host_allocation((void*)task)){
            auto* device_copy = task->copy_to_device();
            if (device_copy == nullptr) {
                // Device memory full; keep in holder queue to retry next cycle.
                executor->holder_queue.enqueue_to_passive_queue(task);
            } else {
                executor->submit(device_copy, round);
                executor->holder_queue.set_tasks_enqueued();
            }
        } else {
            executor->submit(task, round);
            executor->holder_queue.set_tasks_enqueued();
        }
    } else {
        //printf("Deferring task %p back to holder queue\n", task);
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

    andes::unified_free(allocation);

    if (tid == 0) {
        swap_and_drain_free_queues<Executor><<<(active_queue_n_blocks-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, active_queue_n_blocks, active_queue, round);
    }

}


// template <typename Executor, typename Task>
// __global__ void print_stats_kernel(){

// }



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


// Drain host queue: copy spilled tasks back to device memory and submit them.
// Budget is 1/3 of device capacity (at 64 bytes per task) to leave room for
// children and the delayed-free round.
//
// drain_head is the head snapshot captured by the launcher *before* this
// kernel runs.  Every thread uses it directly so no thread can see a head
// value that was already advanced by tid=0's advance() call.
template <typename Executor>
__global__ void drain_host_queue(Executor * executor, uint64_t n_to_drain, uint64_t drain_head, uint32_t round){

    // System-scope fence: ensures this kernel sees all host-pinned-memory writes
    // from preceding device kernels (process_tasks_kernel runs FireAndForget).
    __threadfence_system();

    uint64_t tid = gpu_error::get_tid();

    if (tid >= n_to_drain) return;

    // Spin until the slot is non-null: handles the out-of-order commit window
    // where a concurrent enqueuer has incremented tail but not yet written (or
    // system-fenced) its buffer slot.
    auto task = executor->host_queue->read_at_spin(drain_head, tid);

    // Clear the slot immediately after reading so it is null before we advance
    // head.  This prevents a stale non-null value from being mistaken for a
    // live task in a future drain cycle if the ring ever wraps around.
    uint64_t slot_pos = (drain_head + tid) % executor->host_queue->capacity;
    executor->host_queue->buffer[slot_pos] = nullptr;
    __threadfence_system();

    auto* device_task = task->copy_to_device();

    if (device_task == nullptr) {
        // Device memory full; re-enqueue the host task for the next drain cycle.
        // Host memory is still intact (copy_to_device only frees it on success).
        executor->host_enqueue(task);
    } else if (device_task->ready()) {
        executor->submit(device_task, round);
    } else {
        executor->defer(device_task);
    }

    if (tid == 0) {
        executor->host_queue->advance(n_to_drain);
    }

    __threadfence();
}


// Controller of executor
// handles task dispatch, self-scheduling, cleanup, and termination.
template <typename Executor, typename Task>
__global__ void executor_main_kernel(Executor * executor, uint32_t round){

    __threadfence();

    __shared__ int live_kernel_launches;

    live_kernel_launches = 0;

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
                // Fallback: task doesn't support devirtualized dispatch
                uint64_t n_threads = n_tasks_in_round * my_queue_threads_per_task;
                uint64_t n_blocks = (n_threads-1ULL)/Executor::ExecutorBlockSize+1;
                process_tasks_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, executor->smem_bytes, cudaStreamFireAndForget>>>(executor, round, queue_id, my_queue_threads_per_task, n_tasks_in_round, executor->smem_bytes);
                ANDES_STATS_INC(stats_cdp_launches);
                live_kernel_launches = 1;
            }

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

            // printf("Launching cleanup queue %u with %lu tasks, %lu blocks\n", 
            //        queue_id, n_tasks_in_queue, n_blocks);
            
            andes_assert(executor != nullptr, "Executor is empty?");
            andes_assert(n_blocks != 0, "Bad # of blocks: ", n_blocks, "\n");
            andes_assert(Executor::ExecutorBlockSize != 0, "Bad executor block size of ", Executor::ExecutorBlockSize, "\n");


            clean_tasks_kernel<Executor><<<n_blocks, Executor::ExecutorBlockSize, 0, cudaStreamFireAndForget>>>(executor, round, queue_id, n_blocks, n_tasks_in_queue);
            ANDES_STATS_INC(stats_cdp_launches);
 
        }


    } else {
        //one thread releases free queue
        andes_assert(task_type == 2 && queue_id == 0, "Bad thread selector admitted task type ", task_type, " with queue_id ", queue_id, " TID ", gpu_error::get_tid(), "\n");

        uint64_t deferred_frees = executor->get_deferred_frees_count();

        if (deferred_frees != 0){

            printf("Freeing %lu deferred allocations in round %u\n", deferred_frees, round);

            uint64_t n_deferred_blocks = (deferred_frees-1)/executor->slots_per_block()+1;

            drain_free_queue<Executor><<<(deferred_frees-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, deferred_frees, n_deferred_blocks, round);


        }


    }

    __syncthreads();
    //children must be done.
    //__threadfence();

    if (tid == 0){

        if (live_kernel_launches){
            //relaunch!
            executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);
        } else {
            //global cleanup (if there is any.)

            // First: drain host-spilled tasks back to device
            uint64_t host_tasks = executor->get_host_tasks_count();

            printf("Checking host status: Tasks enqueued %lu\n", host_tasks);

            if (host_tasks != 0){

                uint64_t budget = andes::global_device_capacity_bytes() / 3 / 256;
                uint64_t n_to_drain = host_tasks < budget ? host_tasks : budget;

                printf("Host queue draining %lu/%lu tasks (budget %lu) in round %u\n", n_to_drain, host_tasks, budget, round);

                // Snapshot head before launch so drain_host_queue threads all
                // use the same base index regardless of when they execute.
                uint64_t drain_head = executor->host_queue->head;
                drain_host_queue<Executor><<<(n_to_drain-1)/Executor::ExecutorBlockSize+1, Executor::ExecutorBlockSize, 0, cudaStreamTailLaunch>>>(executor, n_to_drain, drain_head, round);

                executor_main_kernel<Executor, Task><<<(executor->n_queues*2-1)/256+1,256, 0, cudaStreamTailLaunch>>>(executor, round+1);

            } else {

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



}


/**
 * Executor - The executor is in charge of running tasks.
 * Tasks are enqueued in a bulk synchronous phase
 * Three queues are used to execute the tasks efficiently
 * In a given round:
 *  - one queue runs holds tasks being currently run
 *  - one queue accumulates new tasks
 *  - one queue releases tasks.
 */
template <typename Task, template<typename, typename, typename> class Context, uint32_t executorBlockSize=256>
class Executor {
public:

    using my_type = Executor<Task, Context, executorBlockSize>;

    using MultiQueueType = MultiQueue<Task>;

    using smemAllocType = smem_allocator;

    using HolderQueueType = HolderQueue<Task>;

    using FreeQueueType = HolderQueue<Task, true>;

    using HostQueueType = HostRingQueue<Task>;

    static constexpr uint32_t ExecutorBlockSize = executorBlockSize;

    static_assert(sizeof(Task) == 8, "Bad task size");

    andesMemPool<Task> * memory_pool;

    //queues are allocated contiguously.
    MultiQueueType queues[3];

    HolderQueueType holder_queue;

    FreeQueueType free_queue;

    HostQueueType* host_queue;

    //number of queues in each multiQueue - used to control parallelism.
    uint32_t n_queues;

    uint32_t smem_bytes;

    uint32_t num_sms;

#ifdef ANDES_STATS
    unsigned long long stats_cdp_launches;
    unsigned long long stats_rounds;
#endif

    __device__ uint32_t max_blocks() const { return num_sms * 32; }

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
#endif

        host_version->holder_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        host_version->free_queue.populate_internally(tasks_per_queue, host_version->memory_pool);

        host_version->host_queue = andes::host_allocator_initialized()
            ? HostQueueType::create(tasks_per_queue)
            : nullptr;
        
        return gpu_error::move_to_device(host_version);

    }

    __host__ static void free_on_device(my_type * device_version){

        my_type * host_version = gpu_error::move_to_host(device_version);

        for (uint32_t i=0; i < 3; i++){
            host_version->queues[i].free_internally(true);
        }

        host_version->holder_queue.free_internally();

        host_version->free_queue.free_internally();

        if (host_version->host_queue) HostQueueType::destroy(host_version->host_queue);

        andesMemPool<Task>::free_on_device(host_version->memory_pool);
        
        cudaFreeHost(host_version);

    }

#ifdef ANDES_STATS
    __host__ static void print_stats(my_type* device_executor) {
        my_type h;
        cudaMemcpy(&h, device_executor, sizeof(my_type), cudaMemcpyDeviceToHost);
        printf("=== Andes Stats ===\n");
        printf("  CDP2 kernel launches : %llu\n", h.stats_cdp_launches);
        printf("  Executor rounds      : %llu\n", h.stats_rounds);
        printf("===================\n");
    }

    __host__ static void reset_stats(my_type* device_executor) {
        unsigned long long zero = 0;
        size_t offset_launches = offsetof(my_type, stats_cdp_launches);
        size_t offset_rounds   = offsetof(my_type, stats_rounds);
        cudaMemcpy((char*)device_executor + offset_launches, &zero, sizeof(zero), cudaMemcpyHostToDevice);
        cudaMemcpy((char*)device_executor + offset_rounds,   &zero, sizeof(zero), cudaMemcpyHostToDevice);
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

    //context is per-thread
    // but points to shared resources
    // and manages allocation of internal resources.
    // template<typename TaskType>
    // auto __device__ get_context(uint64_t threads_per_task, TaskType * task, uint32_t round){

    //     return Context<my_type, TaskType, smemAllocType>(this, task, round, threads_per_task);

    // }

    // //context with smem annotation
    // template<typename TaskType>
    // auto __device__ get_context_smem(uint64_t threads_per_task, TaskType * task, uint32_t round, smemAllocType * allocator){

    //     return Context<my_type, TaskType, smemAllocType>(this, task, round, threads_per_task, allocator);

    // }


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

    //place into host spill queue - task is in host memory, will be copied back on drain.
    __device__ void host_enqueue(Task task){

        //printf("host_enqueue: task %p, pending before: %llu\n", (void*)task, host_queue->pending());
        host_queue->enqueue(task);

    }

    __device__ void defer_free(void * allocation){

        free_queue.enqueue_to_active_queue((Task) allocation);

    }  

    __device__ uint64_t get_deferred_tasks_count(){

        return holder_queue.get_active_n_tasks();

    }

    __device__ uint64_t get_host_tasks_count(){

        uint64_t count = host_queue ? host_queue->pending() : 0;
        if (count > 0) printf("get_host_tasks_count: %llu\n", count);
        return count;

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

        // Increase per-thread device stack to handle templated call chains
        // (RecurseTask -> subtask -> Gallatin::malloc) that exceed the 1KB default.
        cudaDeviceSetLimit(cudaLimitStackSize, 16384);

        executor_main_kernel<my_type, Task><<<1,128>>>(this, 0);

        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Executor launch error: %s\n", cudaGetErrorString(err));
        }
        
        // Clear handles after tasks complete
        ActiveHandleManager::instance().clear();

#ifdef ANDES_STATS
        print_stats(this);
        reset_stats(this);
#endif
    }

    __device__ bool verify_clean(){
        printf("Debug assertions on, executor beginning cleanup check\n");

        return true;
    }


    
};

} // namespace andes

#endif // andes_TASK_CUH
