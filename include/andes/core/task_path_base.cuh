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
#include <andes/utils/stop_token.cuh>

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

    // Stop scope (utils/stop_token.cuh). stop_own_ is the token given to this
    // flow (FinalizedFlow*::set_stop_token / DeviceFinalizedFlow::set_stop_token);
    // stop_ is the effective one: stop_own_, or the token of the flow that
    // launched this one as a subflow / while body / device subflow. Read by the
    // frontier / wave / recurse operators and by ctx.stop_requested().
    stop_state* stop_ = nullptr;
    stop_state* stop_own_ = nullptr;

    /// Take the launching flow's effective token unless this flow has its own.
    __device__ void inherit_stop_from(const TaskPathBase* parent) {
        stop_state* s = stop_own_ != nullptr ? stop_own_ : (parent != nullptr ? parent->stop_ : nullptr);
        if (stop_ != s) stop_ = s;
    }
    __device__ void inherit_stop(stop_state* parent_stop) {
        stop_state* s = stop_own_ != nullptr ? stop_own_ : parent_stop;
        if (stop_ != s) stop_ = s;
    }
    
    // Note: getNextTask is NOT virtual - each derived class implements its own template version
};

// Host -> device: give a built TaskPath its own stop token (nullptr detaches).
template <typename TP>
__global__ void set_task_path_stop_kernel(TP* tp, stop_state* s) {
    static_cast<TaskPathBase*>(tp)->stop_own_ = s;
    static_cast<TaskPathBase*>(tp)->stop_ = s;
}

} // namespace andes

#endif // andes_TASK_PATH_BASE_CUH
