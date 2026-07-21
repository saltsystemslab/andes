#ifndef andes_MEM_POOL_CUH
#define andes_MEM_POOL_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gpu_error/transfer.cuh>
#include <gpu_error/thread_selectors.cuh>
#include <gpu_error/log.cuh>
#include <andes/utils/managed_alloc.cuh>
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

    // 64-bit for host-scale-out. `size` (block count) can exceed 2^32 for a
    // managed pool that spills to host RAM (a 1 TB pool of 8 B slots is 128 G
    // slots >> 2^32). `allocate_index` is monotonic and NEVER reset — it
    // accumulates every block allocation across every round for the whole run —
    // so at 32 bits it wraps after 2^32 total allocations (hundreds of rounds
    // on a multi-million-block frontier), introducing a `2^32 mod size` phase
    // discontinuity in the ring that can alias a fresh block onto a still-live
    // one even below capacity. 64 bits removes both hazards.
    volatile uint64_t allocate_index;
    uint64_t size;
    uint32_t slots_per_block;
    T * pool;
    // Host-scale-out selector. When false (the default), allocate_from_pool runs
    // the original 32-bit ring arithmetic byte-for-byte, so the hot spawn path
    // pays ZERO extra cost (no 64-bit atomic, no runtime 64-bit modulo). Only a
    // managed/scale-out pool — whose ring can exceed 2^32 slots — takes the
    // 64-bit path. Set once at construction; a per-pool constant, so the branch
    // is perfectly predicted.
    bool wide;


    // `managed` (opt-in host-scale-out): back the task-pointer pool with
    // cudaMallocManaged so the ring can be sized to hold the entire live
    // frontier in host RAM and never wrap. The pool slots are always written
    // (add_task) before they are read (read_task), so the managed pool skips
    // zero-init — that avoids touching, and so forcing resident, the whole
    // (potentially TB-scale) region at construction.
    static __host__ my_type * generate_on_device(uint64_t blocks_in_pool, uint64_t slots_per_block, bool managed=false){

        my_type * host_version = gallatin::utils::get_host_version<my_type>();

        host_version->allocate_index = 0;
        host_version->size = blocks_in_pool;
        host_version->slots_per_block = slots_per_block;
        host_version->wide = managed;


        //raw bytes needed to sustain the bool.
        //uint64_t bytes_needed = sizeof(T)*blocks_in_pool*slots_per_block;

        //printf("Initializing memory pool: \n - %lu bytes in %lu blocks\n - %lu slots of type\n", bytes_needed, blocks_in_pool, slots_per_block);

        if (managed){
            host_version->pool = andes_managed_alloc<T>(1ULL*blocks_in_pool*slots_per_block, /*zero=*/false, /*prefetch=*/false);
        } else {
            host_version->pool = gpu_error::get_device_version(1ULL*blocks_in_pool*slots_per_block);
        }

        return gallatin::utils::move_to_device<my_type>(host_version);

    }

    static __host__ void free_on_device(my_type * device_version){

        my_type * host_version = gallatin::utils::move_to_host<my_type>(device_version);


        cudaFree((T *)host_version->pool);
        cudaFreeHost(host_version);

    }

    __device__ T* allocate_from_pool(){

        if (!wide){
            // Default device path: identical to the pre-scale-out code — 32-bit
            // atomic + 32-bit modulo (the pool is VRAM-bounded, size < 2^32).
            uint32_t* addr = (uint32_t*)&allocate_index;
            uint32_t my_pool_slot = atomicAdd(addr, 1u);
            __threadfence();
            return pool + slots_per_block * (my_pool_slot % (uint32_t)size);
        }

        // Host-scale-out (wide) path: 64-bit index + size so the ring can be
        // sized for the whole >VRAM frontier and never aliases across rounds.
        unsigned long long* addr = (unsigned long long*)&allocate_index;
        uint64_t my_pool_slot = atomicAdd(addr, 1ULL);
        __threadfence();
        return pool + ((uint64_t)slots_per_block * (my_pool_slot % size));

    }

    __device__ void allocate_bulk_from_pool(T** buffers, uint64_t n_buffers){

        if (threadIdx.x == 0) {
            if (!wide){
                uint32_t* addr = (uint32_t*)&allocate_index;
                uint32_t my_pool_slot = atomicAdd(addr, (uint32_t)n_buffers);
                for (uint64_t i = 0; i < n_buffers; i++){
                    gpu_error::store_release(&buffers[i], pool + slots_per_block * (((uint32_t)my_pool_slot + (uint32_t)i) % (uint32_t)size));
                }
            } else {
                unsigned long long* addr = (unsigned long long*)&allocate_index;
                uint64_t my_pool_slot = atomicAdd(addr, (unsigned long long)n_buffers);
                for (uint64_t i = 0; i < n_buffers; i++){
                    gpu_error::store_release(&buffers[i], pool + ((uint64_t)slots_per_block * ((my_pool_slot + i) % size)));
                }
            }
        }
        __syncthreads();

    }
    
};

} // namespace andes

#endif // andes_TASK_CUH
