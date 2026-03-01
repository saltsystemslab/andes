#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/utils/andes_assert.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct ValidateAndDouble {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        andes_assert(x >= 0, "Input must be non-negative\n");
        andes_assert(x < 1000, "Input must be less than 1000\n");
        return wrap(x * 2);
    }
};

struct CheckOdd {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        andes_assert(x % 2 == 1, "Value ", x, " should be odd - but it won't be!\n");
        return true;
    }
};

int main() {

    #ifdef ANDES_DEBUG

    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    auto flow1 = flow(executor)
        .transform(ValidateAndDouble{})
        .filter(CheckOdd{});
    
    auto finalized = flow1.finalize_with_result();
    
    // Test with valid input
    printf("Testing with valid input (42)...\n");
    auto handle1 = finalized.submit(42);
    executor->launch_tasks();
    auto result1 = handle1.get();
    int value1 = result1.template get<0>();
    printf("Result: %d (expected 84)\n", value1);
    
    // Test with invalid input (uncomment to see assertion failure)
    // printf("\nTesting with invalid input (-5)...\n");
    // auto handle2 = finalized.submit(-5);
    // executor->launch_tasks();
    // auto result2 = handle2.get();  // Will fail assertion
    
    TestExecutor::free_on_device(executor);
    
    return (value1 == 84) ? 0 : 1;

    #else 

    printf("\n\n\n\n\n\nAssertions are disabled - you're not going to see how they work!\n");
    printf("Compile with -DANDES_DEBUG=ON to see how assertions trigger - they work even in -O3!\n\n");

    printf("To see how assertions work with cuda-gdb, build with:\n\n");
    printf("    -DCMAKE_BUILD_TYPE=Debug -DANDES_DEBUG=ON\n\nand run this as:\n\n");
    printf("    cuda-gdb ./examples_assertions_example\n\n\n\n\n\n\n");

    #endif
}
