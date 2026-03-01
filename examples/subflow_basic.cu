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

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    auto subflow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{});
    
    auto main_flow = flow(executor)
        .subflow(subflow_chain)
        .transform(AddOne{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    
    auto result = handle.get();
    int value = result.template get<0>();
    
    printf("Result: %d (expected 13)\n", value);
    
    TestExecutor::free_on_device(executor);
    
    return (value == 13) ? 0 : 1;
}
