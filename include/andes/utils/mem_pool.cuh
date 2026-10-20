// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_MEM_POOL_CUH
#define andes_MEM_POOL_CUH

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
    uint32_t size;
    uint32_t slots_per_block;
    T * pool;
    

    static __host__ my_type * generate_on_device(uint64_t blocks_in_pool, uint64_t slots_per_block){

        my_type * host_version = gallatin::utils::get_host_version<my_type>();

        host_version->allocate_index = 0;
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

        T * pool_slot = pool+(slots_per_block*(my_pool_slot % size));

        return pool_slot;

    }

    __device__ void allocate_bulk_from_pool(T** buffers, uint64_t n_buffers){

        if (threadIdx.x == 0) {
            uint32_t* addr = (uint32_t*)&allocate_index;
            uint32_t my_pool_slot = atomicAdd(addr, (uint32_t)n_buffers);
            
            for (uint64_t i = 0; i < n_buffers; i++){
                gpu_error::store_release(&buffers[i], pool + (slots_per_block * ((my_pool_slot + i) % size)));
            }
        }
        __syncthreads();

    }
    
};

} // namespace andes

#endif // andes_TASK_CUH
