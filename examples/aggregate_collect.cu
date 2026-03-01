#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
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

struct PassThrough {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct GetVectorSize {
    template<typename Context, typename Vector>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        return wrap(vec->get_size());
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    
    auto flow1 = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetIndex{})
        .aggregate(PassThrough{})
        .transform(GetVectorSize{});
    
    auto finalized = flow1.finalize_with_result();
    auto handle = finalized.submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t size = result.template get<0>();
    
    printf("Collected %lu values (expected 10)\n", size);
    
    TestExecutor::free_on_device(executor);
    
    return (size == 10) ? 0 : 1;
}
