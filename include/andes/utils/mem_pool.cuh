// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_MEM_POOL_CUH
#define andes_MEM_POOL_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/log.cuh>
#include <andes/utils/andes_assert.cuh>
#include <typeinfo>

namespace andes {


/**
 * Lightweight tasking vector
 * used to set and retrieve tasks
 * lightweight add/free as it occurs in batched phases.
 */
template <typename T>
class andesMemPool {
public:

    using my_type = andesMemPool<T>;

    volatile uint32_t allocate_index;
    // Count of pool blocks returned to the ring via reset_block. Only written
    // under ANDES_DEBUG (in reset_block); read there to detect ring overflow —
    // when (allocate_index - reclaim_index) exceeds `size`, the ring is about
    // to hand out a slot whose previous occupant is still live. The field is
    // always present so the struct layout is identical in Release and Debug.
    volatile uint32_t reclaim_index;
    uint32_t size;
    uint32_t slots_per_block;
    T * pool;
    

    static __host__ my_type * generate_on_device(uint64_t blocks_in_pool, uint64_t slots_per_block){

        my_type * host_version = gallatin::utils::get_host_version<my_type>();

        host_version->allocate_index = 0;
        host_version->reclaim_index = 0;
        host_version->size = blocks_in_pool;
        host_version->slots_per_block = slots_per_block;


        //raw bytes needed to sustain the bool.
        //uint64_t bytes_needed = sizeof(T)*blocks_in_pool*slots_per_block;

        //printf("Initializing memory pool: \n - %lu bytes in %lu blocks\n - %lu slots of type\n", bytes_needed, blocks_in_pool, slots_per_block);

        host_version->pool = gpu_error::get_device_version(1ULL*blocks_in_pool*slots_per_block);

        return gallatin::utils::move_to_device<my_type>(host_version);

    }

    static __host__ void free_on_device(my_type * device_version){

        my_type * host_version = gallatin::utils::move_to_host<my_type>(device_version);


        cudaFree((T *)host_version->pool);
        cudaFreeHost(host_version);

    }

    __device__ T* allocate_from_pool(){

        uint32_t* addr = (uint32_t*)&allocate_index;
        uint32_t my_pool_slot = atomicAdd(addr, 1u);
        __threadfence();

        //clean up if we wrap.
        // if (my_pool_slot % size == 0 && my_pool_slot >= size){
        //     atomicAdd((uint32_t *)&allocate_index, ~size + 1);
        // }

#ifdef ANDES_DEBUG
        // Ring-overflow guard. `live` = blocks handed out but not yet returned
        // (via reset_block) before this one. Including this allocation, the ring
        // holds `live + 1` live blocks; if that exceeds `size` the `% size` wrap
        // below aliases a still-live block by pigeonhole. Compiled out (and no
        // register cost) in Release.
        uint32_t reclaimed = *(volatile uint32_t*)&reclaim_index;
        uint32_t live = my_pool_slot - reclaimed;
        ANDES_CHECK(live < size,
            "task pool ring overflow: %u blocks live >= pool_blocks=%u. The "
            "shared task-pool ring wrapped onto a block still in use. Raise "
            "pool_blocks / pool_capacity on Executor::builder().",
            live, size);
#endif

        T * pool_slot = pool+(slots_per_block*(my_pool_slot % size));

        return pool_slot;

    }

    __device__ void allocate_bulk_from_pool(T** buffers, uint64_t n_buffers){

        if (threadIdx.x == 0) {
            uint32_t* addr = (uint32_t*)&allocate_index;
            uint32_t my_pool_slot = atomicAdd(addr, (uint32_t)n_buffers);

#ifdef ANDES_DEBUG
            // Same ring-overflow guard as allocate_from_pool, for the bulk path.
            uint32_t reclaimed = *(volatile uint32_t*)&reclaim_index;
            uint64_t live = (uint64_t)my_pool_slot + n_buffers - reclaimed;
            ANDES_CHECK(live <= size,
                "task pool ring overflow (bulk): %llu blocks live > "
                "pool_blocks=%u. Raise pool_blocks / pool_capacity.",
                (unsigned long long)live, size);
#endif

            for (uint64_t i = 0; i < n_buffers; i++){
                gpu_error::store_release(&buffers[i], pool + (slots_per_block * ((my_pool_slot + i) % size)));
            }
        }
        __syncthreads();

    }
    
};

} // namespace andes

#endif // andes_TASK_CUH
