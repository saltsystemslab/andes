// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_TASKING_VECTOR_CUH
#define andes_TASKING_VECTOR_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace andes {

/**
 * Lightweight tasking vector
 * used to set and retrieve tasks
 * Uses Gallatin to append/free new segments.
 */

template <typename Task>
class AppendTaskVector {
public:

    uint32_t threads_per_task;
    uint64_t n_tasks;
    andesMemPool<Task *> * memory_pool;

    Task** block_base;

    __host__ __device__ AppendTaskVector(andesMemPool * pool, uint64_t slots_per_pool_block){
        memory_pool = pool;
    }
    
    
};

} // namespace andes

#endif // andes_TASK_CUH
