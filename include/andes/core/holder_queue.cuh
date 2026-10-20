// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_HOLDER_QUEUE
#include <andes/utils/andes_assert.cuh>
#define ANDES_HOLDER_QUEUE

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



/**
 * HolderQueue - this is a pair of queues that support 'held' operations
 * These are operations that can't be scheduled immediately - either due to a dependency
 *  that is unfulfilled or due to an unknown scheduling duration (i.e. recursion delaying a reduction)
 */
template <typename Task, bool uses_mempool = false>
class HolderQueue {
public:

    using queue_type = InternalTaskQueue<Task, uses_mempool>;

    andesMemPool<Task> * memory_pool;

    //queues are allocated contiguously.
    queue_type queues[2];

    uint32_t active_queue=0;

    bool tasks_drained=false;

    __host__ void populate_internally(uint32_t tasks_per_queue, andesMemPool<Task> * external_pool){

        memory_pool = external_pool;

        for (uint32_t i=0; i < 2; i++){
            queues[i].populate_internally(~0U, tasks_per_queue, memory_pool);
        }

        return;
    }

    __host__ void free_internally(){

        for (uint32_t i=0; i < 2; i++){
            queues[i].free_internally();
        }        

    }
    
    //called by a single thread to enplace a prepared task in the queue.
    __device__ void enqueue_to_active_queue(Task my_task){

        andes_assert(active_queue < 2, "HolderQueue: active_queue=", active_queue, " out of [0,1] — state likely corrupted\n");

        queues[active_queue].add_task(my_task);


    }

    //called by a single thread to enplace a prepared task in the backup queue
    __device__ void enqueue_to_passive_queue(Task my_task){

        uint32_t passive_queue = active_queue ^ 1U;

        andes_assert(passive_queue < 2, "HolderQueue: passive_queue=", passive_queue, " (active_queue=", active_queue, ") out of [0,1] — state likely corrupted\n");

        andes_assert(passive_queue != active_queue, "HolderQueue: passive_queue (", passive_queue, ") collided with active_queue (", active_queue, ") — both queues would write the same slot\n");

        queues[passive_queue].add_task(my_task);


    }


    //return the task belonging to a thread issued in this round.
    __device__ Task read_active_task_by_task_id(uint64_t tid){

        return queues[active_queue].read_task(tid);

    }

    //swap queue status - switches active and passive.
    __device__ void switch_active_queue(){

        uint32_t passive_queue = active_queue ^ 1U;

        active_queue = passive_queue;

        //printf("Swapping active queue to %u\n", passive_queue);

        tasks_drained = false;

    }

    __device__ uint32_t get_active_queue(){

        return active_queue;

    }

    __device__ uint32_t get_passive_queue(){

        uint32_t passive_queue = active_queue ^ 1U;

        return passive_queue;

    }


    __device__ uint64_t get_active_n_tasks(){

        andes_assert(active_queue < 2, "HolderQueue: active_queue=", active_queue, " out of [0,1] — state likely corrupted\n");


        return queues[active_queue].get_n_tasks();

    }

    __device__ uint64_t get_passive_n_tasks(){

        uint32_t passive_queue = active_queue ^ 1U;

        andes_assert(passive_queue < 2, "HolderQueue: passive_queue=", passive_queue, " (active_queue=", active_queue, ") out of [0,1] — state likely corrupted\n");


        return queues[passive_queue].get_n_tasks();

    }


    __device__ uint64_t reset_queue(uint32_t queue_id){

        andes_assert(queue_id < 2, "HolderQueue: queue_id=", queue_id, " out of [0,1] (only 2 queues per holder pair)\n");

        return queues[queue_id].reset_queue();
        
    }

    __device__ void reset_queue_block(uint32_t queue_id, uint64_t block_index){
        
        andes_assert(queue_id < 2, "HolderQueue: queue_id=", queue_id, " out of [0,1] (only 2 queues per holder pair)\n");

        queues[queue_id].reset_block(block_index);
    }

    __device__ void set_tasks_enqueued(){
        tasks_drained=true;
    }

    __device__ bool assert_tasks_drained(){
        return tasks_drained;
    }
    
};

} // namespace andes

#endif // andes_TASK_CUH
