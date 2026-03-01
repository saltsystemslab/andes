#ifndef andes_TEST_CONTEXT_CUH
#define andes_TEST_CONTEXT_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace andes {

/**
 * Context type for testing
 * This exposes both dummy API and probes for internal state.
 */

template <typename Executor, typename TaskType, typename smem_allocator>
class TestContext {
public:

    Executor * executor;
    uint32_t round;
    smem_allocator * local_allocator;

    //context boots itself based on the executor.
    __device__ TestContext(Executor * master_executor, TaskType * task, uint32_t ext_round, uint64_t threads_per_task){

        executor = master_executor;
        round = ext_round;
        local_allocator = nullptr;

        return;

    }

    __device__ TestContext(Executor * master_executor, TaskType * task, uint32_t ext_round, uint64_t threads_per_task, smem_allocator * ext_alloc){

        executor = master_executor;
        round = ext_round;
        local_allocator = ext_alloc;

        return;

    }

    //used internally to submit work
    template <typename newTaskType>
    __device__ void submit(newTaskType * newTask){

        if (local_allocator == nullptr){
            executor->submit(newTask, round);
        } else{
            executor->submit_smem(newTask,round, local_allocator);
        }
        
    }
    
    
};

} // namespace andes

#endif // andes_TASK_CUH
