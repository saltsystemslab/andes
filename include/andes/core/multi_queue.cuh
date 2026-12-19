// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_MULTI_QUEUE_CUH
#include <andes/utils/andes_assert.cuh>
#define andes_MULTI_QUEUE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/core/task_queue.cuh>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/loads.cuh>
#include <gpu_error/helpers.cuh>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>
#include <andes/utils/smem_allocator.cuh>

namespace andes {

namespace multi_queue_detail {
// Cold path, kept out of line so the hot enqueue carries no printf code.
template<int = 0>
__device__ __noinline__ void bucket_overflow_trap(uint32_t queue_id, uint32_t n_queues, uint64_t n_threads) {
    printf("andes: a task needs %llu threads (queue bucket %u) but the executor has only %u buckets; "
           "raise runtime_config/builder max_threads_per_task\n",
           (unsigned long long)n_threads, queue_id, n_queues);
    __trap();
}
}  // namespace multi_queue_detail



/**
 * MultiQueue - this instantiates many tasking queues and a shared pool of memory
 * Specify # of queue bits to support, default is always 1
 */
template <typename Task>
class MultiQueue {
public:

    using my_type = MultiQueue<Task>;
    using queue_type = InternalTaskQueue<Task>;

    uint32_t n_queues;


    andesMemPool<Task> * memory_pool;

    //queues are allocated contiguously.
    queue_type * queues;

    __host__ static my_type * generate_on_device(uint32_t ext_n_queues, uint32_t tasks_per_queue, uint64_t blocks_in_pool, uint64_t slots_per_block){

        my_type * host_version = gpu_error::get_host_version();

        host_version->memory_pool = andesMemPool<Task>::generate_on_device(blocks_in_pool, slots_per_block);

        host_version->n_queues = ext_n_queues;

        queue_type * host_queues = gpu_error::get_host_version(host_version->n_queues);

        uint32_t threads_per_task = 1;
        for (uint32_t i=0; i < host_version->n_queues; i++){
            host_queues[i].populate_internally(threads_per_task, tasks_per_queue, host_version->memory_pool);
            threads_per_task*=2;
        }
 
        host_version->queues = gpu_error::move_to_device(host_queues, host_version->n_queues);

        return gpu_error::move_to_device(host_version);

    }

    __host__ static my_type * generate_on_device_shared_pool(uint32_t ext_n_queues, uint32_t tasks_per_queue, andesMemPool<Task> * external_pool){

        my_type * host_version = gpu_error::get_host_version();

        host_version->memory_pool = external_pool;

        host_version->n_queues = ext_n_queues;

        queue_type * host_queues = gpu_error::get_host_version(host_version->n_queues);

        uint32_t threads_per_task = 1;
        for (uint32_t i=0; i < host_version->n_queues; i++){
            host_queues[i].populate_internally(threads_per_task, tasks_per_queue, host_version->memory_pool);
            threads_per_task*=2;
        }
 
        host_version->queues = gpu_error::move_to_device(host_queues, host_version->n_queues);

        return gpu_error::move_to_device(host_version);

    }

    __host__ void populate_internally(uint32_t ext_n_queues, uint32_t tasks_per_queue, andesMemPool<Task> * external_pool){


        memory_pool = external_pool;

        n_queues = ext_n_queues;

        queue_type * host_queues = gpu_error::get_host_version(n_queues);

        uint32_t threads_per_task = 1;
        for (uint32_t i=0; i < n_queues; i++){
            host_queues[i].populate_internally(threads_per_task, tasks_per_queue, memory_pool);
            threads_per_task*=2;
        }
 
        queues = gpu_error::move_to_device(host_queues, n_queues);

        return;
    }



    __host__ static void free_on_device(my_type * device_version, bool shared_pool = false){

        my_type * host_version = gpu_error::move_to_host(device_version);

        queue_type * host_queues = gpu_error::move_to_host(host_version->queues, host_version->n_queues);

        for (uint32_t i=0; i < host_version->n_queues; i++){
            host_queues[i].free_internally();
        }

        cudaFreeHost(host_queues);

        if (!shared_pool){
            andesMemPool<Task>::free_on_device(host_version->memory_pool);
        }
        
        
        cudaFreeHost(host_version);

    }

    __host__ void free_internally(bool shared_pool = false){

        queue_type * host_queues = gpu_error::move_to_host(queues, n_queues);

        for (uint32_t i=0; i < n_queues; i++){
            host_queues[i].free_internally();
        }

        cudaFreeHost(host_queues);

        if (!shared_pool){
            andesMemPool<Task>::free_on_device(memory_pool);
        }
        
    

    }
    
    //called by a single thread to enplace a prepared task in the queue.
    __device__ void enqueue(Task my_task, uint64_t n_threads_in_task){


        uint32_t queue_id = gpu_error::next_pow2_bit(n_threads_in_task);

        andes_assert(queue_id < n_queues, "Request for more threads than queues support, requesting queue_id ", queue_id, " but # of queues is ", n_queues, "\n");
        // Release builds too: an out-of-range bucket would index past queues[]
        // and corrupt the heap (silent illegal-address crashes later). Trap with
        // a clear message instead; the check is one predictable branch.
        if (queue_id >= n_queues) multi_queue_detail::bucket_overflow_trap(queue_id, n_queues, n_threads_in_task);

        queues[queue_id].add_task(my_task);


    }

    //return the task belonging to a thread issued in this round.
    __device__ Task read_task_by_id(uint32_t queue_id, uint64_t tid){

        uint64_t threads_per_task = queues[queue_id].threads_per_task;

        return queues[queue_id].read_task(tid/threads_per_task);

    }

    //return the task belonging to a thread issued in this round.
    __device__ Task read_task_by_task_id(uint32_t queue_id, uint64_t tid){

        return queues[queue_id].read_task(tid);

    }

    __device__ uint64_t get_queue_n_tasks(uint32_t queue_id){

        return queues[queue_id].get_n_tasks();

    }


    __device__ uint64_t reset_queue(uint32_t queue_id){

        return queues[queue_id].reset_queue();
        
    }

    __device__ void reset_queue_block(uint32_t queue_id, uint64_t block_index){
        queues[queue_id].reset_block(block_index);
    }

    
};

} // namespace andes

#endif // andes_TASK_CUH
