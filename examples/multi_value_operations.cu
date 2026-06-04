#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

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
    andes::scoped_runtime rt(8ULL << 30);

    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(4)
        .tasks_per_queue(100)
        .pool_blocks(10)
        .slots_per_block(64)
        .build();
    
    auto flow1 = flow(executor)
        .transform(SplitValue{})
        .transform(AddPair{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    
    auto result = handle.get();
    int value = result;
    
    printf("Result: %d (expected 15)\n", value);

    return (value == 15) ? 0 : 1;
}
