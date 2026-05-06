#ifndef ANDES_HOST_OVERFLOW_QUEUE
#define ANDES_HOST_OVERFLOW_QUEUE

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/global_allocator.cuh>
#include <gpu_error/transfer.cuh>

namespace andes {

/**
 * HostOverflowQueue — overflow buffer for tasks that cannot fit into the
 * device-side InternalTaskQueue (when the per-queue block index would exceed
 * the shared mem-pool capacity).
 *
 * Storage:
 *   - Block buffers are allocated lazily via global_malloc_host (host gallatin).
 *   - block_base[]/block_state[] arrays and per-buffer counters live in device
 *     memory so the enqueue fast path stays atomic-friendly.
 *
 * Lifetime:
 *   - Independent of the executor's 3-queue rotation and andesMemPool. Tasks
 *     stored here persist across rounds until drained.
 *
 * Drain:
 *   - Dual-buffered (active/passive) like HolderQueue. Drain switches active
 *     before walking the now-passive buffer; new spills landing during the
 *     drain go into the new active buffer without race.
 */
template <typename Task>
class HostOverflowQueue {
public:

    using my_type = HostOverflowQueue<Task>;

    static constexpr uint32_t UNALLOCATED = 0;
    static constexpr uint32_t ALLOCATING = 1;
    static constexpr uint32_t READY      = 2;

    uint64_t slots_per_block;
    uint64_t n_blocks;

    volatile uint64_t   n_tasks[2];
    volatile Task**     block_base[2];
    volatile uint32_t*  block_state[2];

    uint32_t active_queue;

    __host__ static my_type * generate_on_device(uint64_t ext_n_blocks, uint64_t ext_slots_per_block){

        my_type * host_version = gpu_error::get_host_version<my_type>();

        host_version->slots_per_block = ext_slots_per_block;
        host_version->n_blocks        = ext_n_blocks;
        host_version->active_queue    = 0;

        for (uint32_t i = 0; i < 2; i++){
            host_version->n_tasks[i]     = 0;
            host_version->block_base[i]  = gpu_error::get_device_version(ext_n_blocks);
            host_version->block_state[i] = gpu_error::get_device_version<uint32_t>(ext_n_blocks);
        }

        return gpu_error::move_to_device(host_version);
    }

    __host__ static void free_on_device(my_type * device_version){

        my_type * host_version = gpu_error::move_to_host(device_version);

        // Block buffers themselves were allocated from the host-gallatin pool;
        // teardown of that pool reclaims them. We only free the device-side
        // pointer/state arrays here.
        for (uint32_t i = 0; i < 2; i++){
            cudaFree((Task**)host_version->block_base[i]);
            cudaFree((uint32_t*)host_version->block_state[i]);
        }
        cudaFreeHost(host_version);
    }

    __device__ void add_task(Task my_task){

        uint32_t buf = active_queue;

        uint64_t pos   = atomicAdd((unsigned long long*)&n_tasks[buf], 1ULL);
        uint64_t block = pos / slots_per_block;
        uint64_t slot  = pos % slots_per_block;

        andes_assert(block < n_blocks,
            "Host overflow queue exhausted: block ", block, " >= n_blocks ", n_blocks, "\n");

        // Fast path: block already allocated
        if (atomicAdd((uint32_t*)&block_state[buf][block], 0) == READY){
            __threadfence_system();
            Task * my_buf = reinterpret_cast<Task*>(
                atomicAdd((unsigned long long int*)&block_base[buf][block], 0ULL));
            andes_assert(my_buf != nullptr, "Host overflow: bad task buffer\n");
            my_buf[slot] = my_task;
            return;
        }

        // Race to allocate the block
        if (slot == 0 &&
            atomicCAS((uint32_t*)&block_state[buf][block], UNALLOCATED, ALLOCATING) == UNALLOCATED){

            Task * task_buffer = (Task*) andes::global_malloc_host(sizeof(Task) * slots_per_block);
            andes_assert(task_buffer != nullptr, "Host overflow: block alloc failed\n");

            uint64_t old = atomicCAS(
                (unsigned long long int*)&block_base[buf][block],
                0ULL, (unsigned long long int)task_buffer);
            __threadfence_system();
            andes_assert(old == 0ULL, "Host overflow: block clobber\n");

            atomicExch((uint32_t*)&block_state[buf][block], READY);
        }

        while (atomicAdd((uint32_t*)&block_state[buf][block], 0) != READY){
            __nanosleep(64);
        }
        __threadfence_system();

        Task * my_buf = reinterpret_cast<Task*>(
            atomicAdd((unsigned long long int*)&block_base[buf][block], 0ULL));
        andes_assert(my_buf != nullptr, "Host overflow: bad task buffer\n");
        my_buf[slot] = my_task;
    }

    __device__ Task read_active_task(uint64_t my_task_id){
        return read_buf_task(active_queue, my_task_id);
    }

    __device__ Task read_passive_task(uint64_t my_task_id){
        return read_buf_task(active_queue ^ 1U, my_task_id);
    }

    __device__ Task read_buf_task(uint32_t buf, uint64_t my_task_id){
        uint64_t block = my_task_id / slots_per_block;
        uint64_t slot  = my_task_id % slots_per_block;
        __threadfence_system();
        Task * block_ptr = (Task*) block_base[buf][block];
        andes_assert(block_ptr != nullptr,
            "Host overflow: nullptr block reading task ", my_task_id, " from buf ", buf, "\n");
        return block_ptr[slot];
    }

    __device__ uint64_t get_active_n_tasks(){
        return n_tasks[active_queue];
    }

    __device__ uint64_t get_passive_n_tasks(){
        return n_tasks[active_queue ^ 1U];
    }

    __device__ uint32_t get_active_queue(){ return active_queue; }
    __device__ uint32_t get_passive_queue(){ return active_queue ^ 1U; }

    __device__ void switch_active_queue(){
        active_queue = active_queue ^ 1U;
    }

    __device__ uint64_t reset_queue(uint32_t qid){
        uint64_t prev = n_tasks[qid];
        n_tasks[qid] = 0;
        return prev;
    }

    __device__ void reset_block(uint32_t qid, uint64_t block_index){
        andes_assert(block_index < n_blocks,
            "Host overflow reset_block: ", block_index, " >= ", n_blocks, "\n");
        Task * old = (Task*)block_base[qid][block_index];
        if (old != nullptr){
            andes::global_free_host((void*)old);
        }
        block_base[qid][block_index] = nullptr;
        atomicExch((uint32_t*)&block_state[qid][block_index], UNALLOCATED);
        __threadfence_system();
    }

    __device__ uint64_t count_passive_blocks(){
        uint32_t passive = active_queue ^ 1U;
        uint64_t n = n_tasks[passive];
        return (n + slots_per_block - 1) / slots_per_block;
    }
};

} // namespace andes

#endif // ANDES_HOST_OVERFLOW_QUEUE
