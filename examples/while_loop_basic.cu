#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

struct Decrement {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 1);
    }
};

struct GreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x > 0;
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
    
    auto loop_body = flow(executor).transform(Decrement{});
    
    auto main_flow = flow(executor)
        .while_loop(GreaterThanZero{}, loop_body);
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(5);
    executor->launch_tasks();
    
    auto result = handle.get();
    int value = result;
    
    printf("Result: %d (expected 0)\n", value);

    return (value == 0) ? 0 : 1;
}
