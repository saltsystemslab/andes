#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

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
    andes::scoped_runtime rt(8ULL << 30);

    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64)
        .build();
    
    auto flow1 = flow(executor)
        .transform(AddOne{})
        .filter(IsEven{})
        .transform(MultiplyTwo{});
    
    auto finalized = flow1.finalize_with_result();
    
    // Test with 5: 5 -> 6 (even, passes) -> 12
    auto handle1 = finalized.submit(5);
    executor->launch_tasks();
    auto result1 = handle1.get();
    int value1 = result1;
    printf("Input 5: Result %d (expected 12)\n", value1);

    return (value1 == 12) ? 0 : 1;
}
