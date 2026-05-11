#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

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
    
    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_capacity(640)
        .build();
    
    auto my_flow = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{});
    
    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit(42);
    executor->launch_tasks();
    
    auto result_tuple = handle.get();
    int result = result_tuple.template get<0>();
    
    printf("Result: %d (expected 86)\n", result);
    
    TestExecutor::free_on_device(executor);
    
    return (result == 86) ? 0 : 1;
}
