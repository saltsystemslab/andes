#ifndef andes_MEM_POOL_CUH
#define andes_MEM_POOL_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/log.cuh>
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
    uint32_t slots_per_block_log2;
    uint32_t slots_per_block_mask;
    T * pool;


    static __host__ my_type * generate_on_device(uint64_t blocks_in_pool, uint64_t slots_per_block){

        if (slots_per_block == 0 || (slots_per_block & (slots_per_block - 1)) != 0) {
            throw std::invalid_argument("andesMemPool: slots_per_block must be a power of two");
        }

        my_type * host_version = gallatin::utils::get_host_version<my_type>();

        host_version->allocate_index = 0;
        host_version->size = blocks_in_pool;
        host_version->slots_per_block = slots_per_block;
        host_version->slots_per_block_mask = (uint32_t)slots_per_block - 1u;
        uint32_t log2 = 0;
        for (uint64_t v = slots_per_block; v > 1; v >>= 1) ++log2;
        host_version->slots_per_block_log2 = log2;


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

};

} // namespace andes

#endif // andes_TASK_CUH
