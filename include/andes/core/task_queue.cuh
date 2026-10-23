// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_TASK_QUEUE_CUH
#include <andes/utils/andes_assert.cuh>
#define andes_TASK_QUEUE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>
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

    // Block allocation states
    static constexpr uint32_t UNALLOCATED = 0;
    static constexpr uint32_t ALLOCATING = 1;
    static constexpr uint32_t READY = 2;

    uint32_t threads_per_task;
    volatile uint64_t n_tasks;

    andesMemPool<Task> * memory_pool;

    volatile Task** block_base;
    volatile uint32_t* block_state;  // State for each block

    __host__ static my_type * generate_on_device(uint32_t ext_thread_per_task, uint64_t min_n_tasks, andesMemPool<Task> * ext_pool){

        my_type * host_version = gpu_error::get_host_version();

        if (ext_pool == nullptr){
            throw std::invalid_argument( "Received nullptr mempool when initializing task queue");
        }

        host_version->memory_pool = ext_pool;

        host_version->threads_per_task = ext_thread_per_task;

        andesMemPool<Task> * host_pool = gpu_error::copy_to_host(ext_pool);

        host_version->block_base = gpu_error::get_device_version(host_pool->size);
        
        uint32_t* temp_state = gpu_error::get_device_version<uint32_t>(host_pool->size);
        host_version->block_state = temp_state;
        
        host_version->n_tasks = 0;

        cudaFreeHost(host_pool);

        return gpu_error::move_to_device(host_version);

    }

    __host__ static void free_on_device(my_type * device_version){

        my_type * host_version = gpu_error::move_to_host(device_version);

        cudaFree(host_version->block_base);
        cudaFree((void*)host_version->block_state);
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

        host_version->block_base = gpu_error::get_device_version(host_pool->size);
        host_version->n_tasks = 0;

        uint32_t* temp_state = gpu_error::get_device_version<uint32_t>(host_pool->size);
        host_version->block_state = temp_state;

        cudaFreeHost(host_pool);

        return;

    }

    __host__ void free_internally(){

 
        cudaFree(block_base);
        cudaFree((uint32_t*)block_state);
        //cudaFreeHost(host_version);

    }

    __device__ void add_task(Task my_task){
        ANDES_FPROF_TT(TT_ADD);
#ifndef ANDES_LEGACY_ADDTASK_PATH
        add_task_warp_coop(my_task);
    }

    // Warp-cooperative enqueue (default). The fast path is the legacy one —
    // per-thread slot reservation, and a lane whose pool block is already
    // READY writes and leaves. Only lanes that miss (block not yet published)
    // cooperate, regrouped by (queue, block) (dynamic coalescing via __activemask /
    // __match_any):
    //   * the block's slot-0 owner, if it is one of them, allocates and
    //     publishes BEFORE the group's __syncwarp;
    //   * then ONE lane per block polls READY (same atomic RMW poll +
    //     __nanosleep as the legacy path) and broadcasts the buffer.
    // No lane spins on work owed by a lane of its own warp that is still in
    // this call, and a block that waits on another warp's owner gets one
    // poller per warp instead of up to 32 RMWs on its state word.
    // ANDES_LEGACY_ADDTASK_PATH restores the per-thread path below.
    __device__ void add_task_warp_coop(Task my_task){
        uint64_t pos = atomicAdd((unsigned long long*)&n_tasks, 1ULL);
        uint32_t block = pos / memory_pool->slots_per_block;
        uint32_t slot  = pos % memory_pool->slots_per_block;

        andes_assert(block < memory_pool->size,
            "Queue overflow in add_task: block ", block, " >= pool size ", memory_pool->size,
            " (n_tasks=", pos, ", slots_per_block=", memory_pool->slots_per_block,
            "). Increase pool_capacity or tasks_per_queue.\n");

        if (gpu_error::load_acquire((const uint32_t*)&block_state[block]) == READY) {
            Task * my_task_buffer = reinterpret_cast<Task*>(
                gpu_error::load_acquire((const uint64_t*)&block_base[block]));
            andes_assert(my_task_buffer != nullptr, "bad task buffer\n");
            my_task_buffer[slot] = my_task;
            return;
        }

        add_task_slow_coop(my_task, block, slot);
    }

    // Slow path of add_task_warp_coop, kept OUT OF LINE: add_task is inlined
    // into every FlowTask instantiation, and inlining this body there grew
    // the generic task code ~35-40% (radix_tree SASS 66.8K -> 74.1K
    // instructions, ~2% slower on d4067 although the path is cold there).
    __device__ __noinline__ void add_task_slow_coop(Task my_task, uint32_t block, uint32_t slot){
        ANDES_FPROF_TT(TT_ADDSLOW);
        const uint32_t waiting = __activemask();
        uint32_t lane; asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
        // Key on the block's state word: unique per (queue, block). Lanes of one
        // warp may be enqueuing into DIFFERENT queues whose block indices match.
        const uint32_t bpeers = __match_any_sync(waiting, (unsigned long long)(uintptr_t)&block_state[block]);

        if (slot == 0 &&
            atomicCAS((uint32_t*)&block_state[block], UNALLOCATED, ALLOCATING) == UNALLOCATED) {
            Task* task_buffer;
            if constexpr(uses_mempool){
                task_buffer = memory_pool->allocate_from_pool();
            } else {
                task_buffer = (Task *) andes::global_malloc(sizeof(Task)*memory_pool->slots_per_block);
            }
            andes_assert(task_buffer != nullptr, "Task buffer is nullptr");
            uint64_t old = atomicCAS((unsigned long long int *)&block_base[block], 0ULL, (unsigned long long int)task_buffer);
            __threadfence();
            andes_assert(old == 0, "Overwrite set block\n");
            atomicExch((uint32_t*)&block_state[block], READY);
        }
        __syncwarp(bpeers);   // an in-group owner has published before anyone polls

        const uint32_t bleader = __ffs(bpeers) - 1u;
        unsigned long long buf = 0;
        if (lane == bleader) {
            while (atomicAdd((uint32_t*)&block_state[block], 0) != READY) {
                __nanosleep(64);
            }
            __threadfence();
            buf = atomicAdd((unsigned long long int *)&block_base[block], 0ULL);
        }
        buf = __shfl_sync(bpeers, buf, bleader);
        Task * my_task_buffer = reinterpret_cast<Task*>(buf);
        andes_assert(my_task_buffer != nullptr, "bad task buffer\n");
        my_task_buffer[slot] = my_task;
    }

    // Legacy per-thread enqueue (ANDES_LEGACY_ADDTASK_PATH).
    __device__ void add_task_per_thread(Task my_task){
#endif

        uint64_t pos = atomicAdd((unsigned long long*)&n_tasks, 1ULL);
        uint32_t block = pos / memory_pool->slots_per_block;
        uint32_t slot  = pos % memory_pool->slots_per_block;

        andes_assert(block < memory_pool->size,
            "Queue overflow in add_task: block ", block, " >= pool size ", memory_pool->size,
            " (n_tasks=", pos, ", slots_per_block=", memory_pool->slots_per_block,
            "). Increase pool_capacity or tasks_per_queue.\n");

        // Fast path: block already allocated.
        //
        // The block's task buffer is acquire-loaded: a single acquire-load of
        // block_state pairs with the allocator's release (atomicExch READY,
        // below, after its __threadfence), so block_base's publication is
        // visible without a per-thread device-wide __threadfence. That fence,
        // executed once per enqueued task, was a dominant cost of spawn-heavy
        // flows (~14% of a for_each fan-out pipeline at 8M tasks/stage on H200);
        // replacing it is memory-clean across the full compute-sanitizer suite
        // (35 suites / 415 tests, 0 errors). See project_spawn_enqueue_atomic_bottleneck.
        // Define ANDES_LEGACY_ADDTASK_FENCE to restore the old atomic-read +
        // __threadfence path.
#ifndef ANDES_LEGACY_ADDTASK_FENCE
        if (gpu_error::load_acquire((const uint32_t*)&block_state[block]) == READY) {
            Task * my_task_buffer = reinterpret_cast<Task*>(
                gpu_error::load_acquire((const uint64_t*)&block_base[block]));
            andes_assert(my_task_buffer != nullptr, "bad task buffer\n");
            my_task_buffer[slot] = my_task;
            return;
        }
#else
        if (atomicAdd((uint32_t*)&block_state[block], 0) == READY) {

            __threadfence();

            Task * my_task_buffer = reinterpret_cast<Task*>(atomicAdd((unsigned long long int *)&block_base[block], 0ULL));

            andes_assert(my_task_buffer != nullptr, "bad task buffer\n");

            my_task_buffer[slot] = my_task;

            return;
        }
#endif

        // Slow path: this task's pool block is not published yet.
        ANDES_FPROF_TT(TT_ADDSLOW);
        // Try to become the allocator for this block
        if (slot == 0 &&
            atomicCAS((uint32_t*)&block_state[block], UNALLOCATED, ALLOCATING) == UNALLOCATED) {

            // This thread won the race - allocate the block

            Task* task_buffer;

            if constexpr(uses_mempool){
                task_buffer = memory_pool->allocate_from_pool();
            } else {
                task_buffer = (Task *) andes::global_malloc(sizeof(Task)*memory_pool->slots_per_block);
            }
            andes_assert(task_buffer != nullptr, "Task buffer is nullptr");


            uint64_t old = atomicCAS((unsigned long long int *)&block_base[block], 0ULL, (unsigned long long int)task_buffer);
            

            //gpu_error::store_release((Task**)&block_base[block], task_buffer);
            __threadfence();

            andes_assert(old == 0, "Overwrite set block\n");

            andes_assert(block_base[block] == task_buffer, "Task buffer must be set\n");

            // Mark block as ready
            atomicExch((uint32_t*)&block_state[block], READY);
        }

        // Wait until block is ready (no deadlock: allocation happens in single thread)
        while (atomicAdd((uint32_t*)&block_state[block], 0) != READY) {
            __nanosleep(64);
        }

        __threadfence();

        Task * my_task_buffer = reinterpret_cast<Task*>(atomicAdd((unsigned long long int *)&block_base[block], 0ULL));


        andes_assert(my_task_buffer != nullptr, "bad task buffer\n");

        my_task_buffer[slot] = my_task;

    }


    // Batched enqueue for spawn bundling (Lever C). Reserves `n` contiguous
    // slots with a SINGLE atomicAdd on n_tasks (vs n atomicAdds for n add_task
    // calls — the measured spawn bottleneck), then writes each task using the
    // EXACT same block allocate/publish/READY handshake as add_task, so the
    // block-state machine (READY marker, reset/reuse) stays identical to the
    // per-task path. One caller thread; block slot-0 owner allocates+publishes,
    // others spin on READY (no cycle: allocation has no back-dependency).
    __device__ void add_tasks_batch(Task * tasks, uint32_t n){
        if (n == 0) return;
        uint64_t base = atomicAdd((unsigned long long int *)&n_tasks, (unsigned long long int)n);
        andes_assert((base + (uint64_t)n - 1) / memory_pool->slots_per_block < memory_pool->size,
            "Queue overflow in add_tasks_batch: last block ",
            (base + (uint64_t)n - 1) / memory_pool->slots_per_block, " >= pool size ",
            memory_pool->size, " (base=", base, ", n=", n, ")\n");

        for (uint32_t i = 0; i < n; i++){
            uint64_t pos = base + (uint64_t)i;
            uint32_t block = pos / memory_pool->slots_per_block;
            uint32_t slot  = pos % memory_pool->slots_per_block;

            // Fast path: block already READY (mirrors add_task).
            if (gpu_error::load_acquire((const uint32_t*)&block_state[block]) == READY) {
                Task * buf = reinterpret_cast<Task*>(
                    gpu_error::load_acquire((const uint64_t*)&block_base[block]));
                andes_assert(buf != nullptr, "bad task buffer (batch fast)\n");
                buf[slot] = tasks[i];
                continue;
            }

            // Slot-0 owner allocates + publishes the block.
            if (slot == 0 &&
                atomicCAS((uint32_t*)&block_state[block], UNALLOCATED, ALLOCATING) == UNALLOCATED) {
                Task* task_buffer;
                if constexpr(uses_mempool){
                    task_buffer = memory_pool->allocate_from_pool();
                } else {
                    task_buffer = (Task *) andes::global_malloc(sizeof(Task)*memory_pool->slots_per_block);
                }
                andes_assert(task_buffer != nullptr, "Task buffer is nullptr (batch)\n");
                uint64_t old = atomicCAS((unsigned long long int *)&block_base[block], 0ULL,
                                         (unsigned long long int)task_buffer);
                __threadfence();
                andes_assert(old == 0, "Overwrite set block (batch)\n");
                atomicExch((uint32_t*)&block_state[block], READY);
            }

            while (atomicAdd((uint32_t*)&block_state[block], 0) != READY) {
                __nanosleep(64);
            }
            __threadfence();
            Task * buf = reinterpret_cast<Task*>(
                atomicAdd((unsigned long long int *)&block_base[block], 0ULL));
            andes_assert(buf != nullptr, "bad task buffer (batch)\n");
            buf[slot] = tasks[i];
        }
        __threadfence();
    }

    __device__ void add_bulk_tasks(Task * tasks, uint64_t incoming_n_tasks){

        uint64_t my_task_position = atomicAdd((unsigned long long int *)&n_tasks, (unsigned long long int)incoming_n_tasks);

        // Bounds check: last block touched must fit in the pool.
        if (incoming_n_tasks > 0) {
            uint64_t last_block = (my_task_position + incoming_n_tasks - 1) / memory_pool->slots_per_block;
            andes_assert(last_block < memory_pool->size,
                "Queue overflow in add_bulk_tasks: last block ", last_block, " >= pool size ", memory_pool->size,
                " (n_tasks=", my_task_position, "+", incoming_n_tasks,
                ", slots_per_block=", memory_pool->slots_per_block,
                "). Increase pool_capacity or tasks_per_queue.\n");
        }

        uint64_t n_tasks_processed = 0;

        // Fill remaining slots in current block if not aligned
        if (my_task_position % memory_pool->slots_per_block != 0){

            __threadfence(); 
            Task * my_task_buffer = reinterpret_cast<Task*>(gpu_error::load_acquire(reinterpret_cast<const uint64_t*>(&block_base[my_task_position/memory_pool->slots_per_block])));

            while (my_task_buffer == nullptr){
                __threadfence(); 
                my_task_buffer = reinterpret_cast<Task*>(gpu_error::load_acquire(reinterpret_cast<const uint64_t*>(&block_base[my_task_position/memory_pool->slots_per_block])));
            }

            uint64_t start_slot = my_task_position % memory_pool->slots_per_block;
            uint64_t n_slots_in_old_buffer = memory_pool->slots_per_block - start_slot;
            uint64_t n_to_copy = (incoming_n_tasks < n_slots_in_old_buffer) ? incoming_n_tasks : n_slots_in_old_buffer;

            for (uint64_t i = 0; i < n_to_copy; i++){
                my_task_buffer[start_slot + i] = tasks[n_tasks_processed++];
            }
        }

        // Process full blocks
        while (n_tasks_processed < incoming_n_tasks){
            uint64_t current_position = my_task_position + n_tasks_processed;
            uint64_t remaining = incoming_n_tasks - n_tasks_processed;

            Task * task_buffer = memory_pool->allocate_from_pool();
            andes_assert(task_buffer != nullptr, "Task buffer is nullptr");

            gpu_error::store_release((Task**)&block_base[current_position/memory_pool->slots_per_block], task_buffer);
            __threadfence(); 

            uint64_t n_to_copy = (remaining < memory_pool->slots_per_block) ? remaining : memory_pool->slots_per_block;
            for (uint64_t i = 0; i < n_to_copy; i++){
                task_buffer[i] = tasks[n_tasks_processed++];
            }
        }
        
        __threadfence();

    }


    //take in SMEM as sharable scratch.
    __device__ void add_bulk_tasks_parallel(Task * tasks, uint64_t incoming_n_tasks, uint64_t * smem){

        //force sync - all threads must participate.
        __syncthreads();

        uint64_t starting_task_position;
        if (threadIdx.x == 0){

            starting_task_position = atomicAdd((unsigned long long int *)&n_tasks, (unsigned long long int)incoming_n_tasks);
            smem[0] = starting_task_position;
        }
        __syncthreads();

        starting_task_position = smem[0];

        // Bounds check: last block touched must fit in the pool.
        if (threadIdx.x == 0 && incoming_n_tasks > 0) {
            uint64_t last_block = (starting_task_position + incoming_n_tasks - 1) / memory_pool->slots_per_block;
            andes_assert(last_block < memory_pool->size,
                "Queue overflow in add_bulk_tasks_parallel: last block ", last_block, " >= pool size ", memory_pool->size,
                " (n_tasks=", starting_task_position, "+", incoming_n_tasks,
                ", slots_per_block=", memory_pool->slots_per_block,
                "). Increase pool_capacity or tasks_per_queue.\n");
        }

        //how far into the current block are we?
        uint64_t overflow = starting_task_position % memory_pool->slots_per_block;

        uint64_t n_blocks_to_allocate = 0;
        
        if (overflow == 0) {
            // Starting at block boundary, allocate all needed blocks
            n_blocks_to_allocate = (incoming_n_tasks + memory_pool->slots_per_block - 1) / memory_pool->slots_per_block;
        } else {
            // Starting mid-block, only allocate subsequent blocks
            uint64_t remainder = memory_pool->slots_per_block - overflow;
            if (incoming_n_tasks > remainder) {
                n_blocks_to_allocate = (incoming_n_tasks - remainder + memory_pool->slots_per_block - 1) / memory_pool->slots_per_block;
            }
        }

        uint64_t first_block_to_alloc = (overflow == 0) ? 
            (starting_task_position / memory_pool->slots_per_block) : 
            (starting_task_position / memory_pool->slots_per_block + 1);

        andes_assert(n_blocks_to_allocate <= (incoming_n_tasks-1)/memory_pool->slots_per_block+1, "Allocation issue ", n_blocks_to_allocate, " > ", (incoming_n_tasks-1)/memory_pool->slots_per_block+1, "\n");

        // Allocate blocks in parallel
        if (n_blocks_to_allocate > 0) {

            memory_pool->allocate_bulk_from_pool((Task**)&block_base[first_block_to_alloc], n_blocks_to_allocate);
        }
        __syncthreads();
        __threadfence();

        // Now all threads cooperatively write tasks
        uint64_t n_tasks_processed = 0;

        // Process full blocks in parallel
        while (n_tasks_processed < incoming_n_tasks){
            uint64_t current_task_pos = starting_task_position + n_tasks_processed;
            uint64_t current_block = current_task_pos / memory_pool->slots_per_block;
            uint64_t slot_offset = current_task_pos % memory_pool->slots_per_block;
            uint64_t remaining = incoming_n_tasks - n_tasks_processed;
            
            Task * task_buffer = reinterpret_cast<Task*>(gpu_error::load_acquire(reinterpret_cast<const uint64_t*>(&block_base[current_block])));

            while (task_buffer == nullptr){
                __threadfence(); 
                task_buffer = reinterpret_cast<Task*>(gpu_error::load_acquire(reinterpret_cast<const uint64_t*>(&block_base[current_block])));
            }
            
            uint64_t slots_available = memory_pool->slots_per_block - slot_offset;
            uint64_t n_to_copy = (remaining < slots_available) ? remaining : slots_available;
            for (uint64_t i = threadIdx.x; i < n_to_copy; i += blockDim.x){

                andes_assert(task_buffer != nullptr, "bad task buffer");
                andes_assert(n_tasks_processed+i < incoming_n_tasks, "Bad n tasks - too large");

                task_buffer[slot_offset + i] = tasks[n_tasks_processed + i];
            }
            n_tasks_processed += n_to_copy;
            
        }

        __syncthreads();
        
        __threadfence();

    }

    __device__ Task read_task(uint64_t my_task_id){

        __threadfence();

        uint64_t my_task_buffer = my_task_id/memory_pool->slots_per_block;
        uint64_t my_internal_index = my_task_id % memory_pool->slots_per_block;

        andes_assert(my_task_buffer < memory_pool->size,
            "Out-of-bounds read in read_task: block ", my_task_buffer, " >= pool size ", memory_pool->size,
            " (my_task_id=", my_task_id, ", slots_per_block=", memory_pool->slots_per_block, ")\n");

        Task* block_ptr = (Task *) block_base[my_task_buffer];
        
        andes_assert(block_ptr != nullptr, "Block ", my_task_buffer, " is nullptr when reading task ", my_task_id, "\n");
        
        Task result = block_ptr[my_internal_index];

        return result;

    }

    __device__ uint64_t count_allocated_blocks() {
        uint64_t total_blocks = (n_tasks + memory_pool->slots_per_block - 1) / memory_pool->slots_per_block;
        return total_blocks;
    }

    __device__ uint64_t reset_queue() {

        uint64_t stored_n_tasks = n_tasks;
        n_tasks = 0;
        return stored_n_tasks;
    }

    __device__ void reset_block(uint64_t block_index) {

        andes_assert(block_index < memory_pool->size, "Block index ", block_index, " >= pool size ", memory_pool->size, "\n");

        if (!uses_mempool){
            andes::global_free((void *)block_base[block_index]);
        }

        block_base[block_index] = nullptr;
        atomicExch((uint32_t*)&block_state[block_index], UNALLOCATED);
        __threadfence(); 

    }

    __device__ uint64_t get_n_tasks(){

        return n_tasks;
        //return atomicAdd((unsigned long long int *)&n_tasks, 0ULL);
    }
    
    
};

} // namespace andes

#endif // andes_TASK_CUH
