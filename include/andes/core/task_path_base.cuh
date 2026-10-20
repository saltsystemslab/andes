// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_TASK_PATH_BASE_CUH
#define andes_TASK_PATH_BASE_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <andes/core/task_queue.cuh>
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
#include <andes/core/task_base.cuh>

namespace andes {

/**
 * TaskPathBase
 * - This is the base of all chains of tasks
 *  - it contains all of the information of a flow and is the location of the future.
 *  - all tasks must stem from taskBase.
 *  - futures are controlled via the taskBase.
 */
class TaskPathBase {
public:
    virtual ~TaskPathBase() = default;
    virtual __device__ bool isFinished() const = 0;
    virtual __device__ void destroy() = 0;
    
    // Note: getNextTask is NOT virtual - each derived class implements its own template version
};

} // namespace andes

#endif // andes_TASK_PATH_BASE_CUH
