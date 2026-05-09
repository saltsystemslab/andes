#ifndef andes_TASK_QUEUE_CUH
#include <andes/utils/andes_assert.cuh>
#define andes_TASK_QUEUE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/log.cuh>
#include <gpu_error/loads.cuh>
#include <andes/utils/mem_pool.cuh>
#include <andes/core/task_base.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/global_allocator.cuh>

namespace andes {


/**
 * TaskQueue
 *  -     structure that manages storage of tasks. Task pointers are given to the taskQueue to store in a given round
 *    and the queue is cleaned in bulk.
 *  -     by default, uses an integrated MemPool to bound usage of queue.
 *    This comes with the caveat that the entire queue must be drained in exactly two rounds of the iterator
 *    Otherwise, there is no guarantee from the mempool that double allocation won't occur.
 *  -     setting uses_mempool to false falls back to 
 */
template <typename Task, bool uses_mempool=true>
class InternalTaskQueue {
public:

    using my_type = InternalTaskQueue<Task, uses_mempool>;

    uint32_t threads_per_task;
    volatile uint64_t n_tasks;

    andesMemPool<Task> * memory_pool;

    // Allocation/publication signal for each block. nullptr = block not yet
    // allocated for this round; non-null = buffer ready to write.
    // All accesses go through ld.acquire / st.release (load_acquire /
    // store_release) so producers and the eventual allocator never mix
    // atomic and plain accesses on this address.
    Task** block_base;

    __host__ static my_type * generate_on_device(uint32_t ext_thread_per_task, uint64_t min_n_tasks, andesMemPool<Task> * ext_pool){

        my_type * host_version = gpu_error::get_host_version();

        if (ext_pool == nullptr){
            throw std::invalid_argument( "Received nullptr mempool when initializing task queue");
        }

        host_version->memory_pool = ext_pool;

        host_version->threads_per_task = ext_thread_per_task;

        andesMemPool<Task> * host_pool = gpu_error::copy_to_host(ext_pool);

        host_version->block_base = gpu_error::get_device_version<Task*>(host_pool->size);

        host_version->n_tasks = 0;

        cudaFreeHost(host_pool);

        return gpu_error::move_to_device(host_version);

    }

    __host__ static void free_on_device(my_type * device_version){

        my_type * host_version = gpu_error::move_to_host(device_version);

        cudaFree(host_version->block_base);
        cudaFreeHost(host_version);

    }

    __host__ void populate_internally(uint32_t ext_thread_per_task, uint64_t min_n_tasks, andesMemPool<Task> * ext_pool){

        my_type * host_version = this;

        if (ext_pool == nullptr){
            throw std::invalid_argument( "Received nullptr mempool when initializing task queue");
        }

        host_version->memory_pool = ext_pool;

        host_version->threads_per_task = ext_thread_per_task;

        andesMemPool<Task> * host_pool = gpu_error::copy_to_host(ext_pool);

        host_version->block_base = gpu_error::get_device_version<Task*>(host_pool->size);
        host_version->n_tasks = 0;

        cudaFreeHost(host_pool);

        return;

    }

    __host__ void free_internally(){


        cudaFree(block_base);
        //cudaFreeHost(host_version);

    }

    __device__ void add_task(Task my_task){

        // Warp-coalesced bump of n_tasks. Threads in the same warp that target
        // this same queue (matched by `this`) collectively do one atomicAdd
        // and partition the returned base by intra-warp rank. Threads that
        // happen to target a different queue (different `this`) still get
        // their own atomic, but at least lanes hitting the same queue serialize
        // through a single L2 atomic instead of 32.
        const unsigned active = __activemask();
        const unsigned long long key = reinterpret_cast<unsigned long long>(this);
        const unsigned match = __match_any_sync(active, key);
        const unsigned my_lane = threadIdx.x & 31u;
        const unsigned predecessors = match & ((1u << my_lane) - 1u);
        const unsigned rank = __popc(predecessors);
        const unsigned count = __popc(match);
        const int leader_lane = __ffs(match) - 1;

        uint64_t base;
        if ((int)my_lane == leader_lane){
            base = atomicAdd((unsigned long long*)&n_tasks, (unsigned long long)count);
        }
        base = __shfl_sync(match, base, leader_lane);
        const uint64_t pos = base + rank;

        const uint32_t log2 = memory_pool->slots_per_block_log2;
        const uint32_t mask = memory_pool->slots_per_block_mask;
        const uint32_t block = (uint32_t)(pos >> log2);
        const uint32_t slot  = (uint32_t)(pos & mask);

        // Single-state publish: nullptr = not yet allocated, non-null = ready.
        // All readers/writers on this address use ld.acquire/st.release, so
        // there's no mixed-mode hazard with any thread in any warp.
        Task* buf = gpu_error::load_acquire(reinterpret_cast<Task* const*>(&block_base[block]));

        if (buf == nullptr){
            if (slot == 0){
                // Sole allocator for this block (slot 0 is unique per block).
                if constexpr(uses_mempool){
                    buf = memory_pool->allocate_from_pool();
                } else {
                    buf = (Task*) andes::global_malloc(sizeof(Task)*memory_pool->slots_per_block);
                }
                andes_assert(buf != nullptr, "Task buffer is nullptr");
                gpu_error::store_release(&block_base[block], buf);
            } else {
                // Wait for the slot-0 thread to publish.
                do {
                    __nanosleep(64);
                    buf = gpu_error::load_acquire(reinterpret_cast<Task* const*>(&block_base[block]));
                } while (buf == nullptr);
            }
        }

        buf[slot] = my_task;
    }


    __device__ void add_bulk_tasks(Task * tasks, uint64_t incoming_n_tasks){

        const uint32_t log2 = memory_pool->slots_per_block_log2;
        const uint32_t mask = memory_pool->slots_per_block_mask;
        const uint32_t spb  = memory_pool->slots_per_block;

        uint64_t my_task_position = atomicAdd((unsigned long long int *)&n_tasks, (unsigned long long int)incoming_n_tasks);

        uint64_t n_tasks_processed = 0;

        // Fill remaining slots in the partially-filled block (if unaligned).
        if ((my_task_position & mask) != 0){

            uint64_t blk = my_task_position >> log2;
            Task * my_task_buffer = gpu_error::load_acquire(reinterpret_cast<Task* const*>(&block_base[blk]));
            while (my_task_buffer == nullptr){
                __nanosleep(64);
                my_task_buffer = gpu_error::load_acquire(reinterpret_cast<Task* const*>(&block_base[blk]));
            }

            uint64_t start_slot = my_task_position & mask;
            uint64_t n_slots_in_old_buffer = spb - start_slot;
            uint64_t n_to_copy = (incoming_n_tasks < n_slots_in_old_buffer) ? incoming_n_tasks : n_slots_in_old_buffer;

            for (uint64_t i = 0; i < n_to_copy; i++){
                my_task_buffer[start_slot + i] = tasks[n_tasks_processed++];
            }
        }

        // Process full blocks: this thread is uniquely responsible (it owns
        // slot 0 of each remaining block), so we allocate and publish
        // directly with a release-store.
        while (n_tasks_processed < incoming_n_tasks){
            uint64_t current_position = my_task_position + n_tasks_processed;
            uint64_t remaining = incoming_n_tasks - n_tasks_processed;
            uint64_t blk = current_position >> log2;

            Task * task_buffer = memory_pool->allocate_from_pool();
            andes_assert(task_buffer != nullptr, "Task buffer is nullptr");

            gpu_error::store_release(&block_base[blk], task_buffer);

            uint64_t n_to_copy = (remaining < spb) ? remaining : spb;
            for (uint64_t i = 0; i < n_to_copy; i++){
                task_buffer[i] = tasks[n_tasks_processed++];
            }
        }
    }


    __device__ Task read_task(uint64_t my_task_id){

        // Cross-kernel ordering: the writer kernel ended (and so did its
        // tail-launched cleanup) before this kernel was launched, so the
        // pointer and slot stores are already visible. No explicit fence
        // needed.
        const uint32_t log2 = memory_pool->slots_per_block_log2;
        const uint32_t mask = memory_pool->slots_per_block_mask;
        uint64_t my_task_buffer = my_task_id >> log2;
        uint64_t my_internal_index = my_task_id & mask;

        Task* block_ptr = block_base[my_task_buffer];

        andes_assert(block_ptr != nullptr, "Block ", my_task_buffer, " is nullptr when reading task ", my_task_id, "\n");

        return block_ptr[my_internal_index];

    }

    __device__ uint64_t count_allocated_blocks() {
        const uint32_t log2 = memory_pool->slots_per_block_log2;
        const uint32_t mask = memory_pool->slots_per_block_mask;
        uint64_t n = n_tasks;
        return (n + mask) >> log2;
    }

    __device__ uint64_t reset_queue() {

        uint64_t stored_n_tasks = n_tasks;
        n_tasks = 0;
        return stored_n_tasks;
    }

    __device__ void reset_block(uint64_t block_index) {

        andes_assert(block_index < memory_pool->size, "Block index ", block_index, " >= pool size ", memory_pool->size, "\n");

        if constexpr (!uses_mempool){
            andes::global_free((void *)block_base[block_index]);
        }

        // Re-arm for the next round. A release-store paired with the
        // load-acquire in add_task closes the round-to-round ordering.
        gpu_error::store_release(&block_base[block_index], (Task*)nullptr);
    }

    __device__ uint64_t get_n_tasks(){

        return n_tasks;
        //return atomicAdd((unsigned long long int *)&n_tasks, 0ULL);
    }
    
    
};

} // namespace andes

#endif // andes_TASK_CUH
