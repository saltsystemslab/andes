#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct GenerateRange {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const {
        return DIMS<1>(10);
    }
};

struct GetIndex {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(start + coords[0]);
    }
};

struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static int get_default() {
        return 0;
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    
    auto flow1 = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetIndex{})
        .reduce(ReducerWrapper<SumReducer>{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(10);
    executor->launch_tasks();
    
    auto result = handle.get();
    int value = result.template get<0>();
    
    printf("Sum: %d (expected 145)\n", value);
    
    TestExecutor::free_on_device(executor);
    
    return (value == 145) ? 0 : 1;
}
