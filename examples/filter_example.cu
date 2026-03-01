#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x % 2 == 0;
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    auto flow1 = flow(executor)
        .transform(AddOne{})
        .filter(IsEven{})
        .transform(MultiplyTwo{});
    
    auto finalized = flow1.finalize_with_result();
    
    // Test with 5: 5 -> 6 (even, passes) -> 12
    auto handle1 = finalized.submit(5);
    executor->launch_tasks();
    auto result1 = handle1.get();
    int value1 = result1.template get<0>();
    printf("Input 5: Result %d (expected 12)\n", value1);
    
    TestExecutor::free_on_device(executor);
    
    return (value1 == 12) ? 0 : 1;
}
