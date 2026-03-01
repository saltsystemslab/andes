#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct SplitValue {
    template<typename Context>
    __device__ CudaTuple<int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2);
    }
};

struct AddPair {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        return wrap(a + b);
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    auto flow1 = flow(executor)
        .transform(SplitValue{})
        .transform(AddPair{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    
    auto result = handle.get();
    int value = result.template get<0>();
    
    printf("Result: %d (expected 15)\n", value);
    
    TestExecutor::free_on_device(executor);
    
    return (value == 15) ? 0 : 1;
}
