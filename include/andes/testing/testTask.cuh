// SPDX-License-Identifier: BSD-3-Clause
#ifndef andes_TEST_CONTEXT_CUH
#define andes_TEST_CONTEXT_CUH

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace andes {

/**
 * Context type for testing
 * This exposes both dummy API and probes for internal state.
 */

class TestTask {
public:


    //context boots itself based on the executor.
    template <typename ContextType>
    __device__ void run(ContextType & context){

      printf("Task executing!\n");

    }
    
    
};

} // namespace andes

#endif // andes_TASK_CUH
