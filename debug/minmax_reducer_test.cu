#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <limits>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// Reducer that tracks both min and max
struct MinMaxReducer {
    int min_val;
    int max_val;
    uint32_t finalized_flag;
    
    __device__ MinMaxReducer() : min_val(INT_MAX), max_val(INT_MIN), finalized_flag(0) {}
    
    __device__ static constexpr int default_value() { 
        return INT_MAX; 
    }
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        auto result = atomicMin(&min_val, value);
        atomicMax(&max_val, value);
        __threadfence();
        return result;
    }
    
    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ CudaTuple<int, int> get_result() const {
        return CudaTuple<int, int>(min_val, max_val);
    }
};

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t input) const {
        return DIMS<1>(input);
    }
};

struct Identity {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int id) const {
        return wrap(ctx.get_task_id());
    }
};

int main() {
    printf("Testing MinMax reducer with CudaTuple output\n");

    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'00, 10'000, 1024);
    
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(Identity{})
        .reduce(MinMaxReducer{});
    
    auto future = test_flow.finalize_with_result().submit(1000);
    executor->launch_tasks();

    cudaDeviceSynchronize();
    
    auto result = future.get();
    int min_result = result.template get<0>();
    int max_result = result.template get<1>();
    
    printf("Min: %d (expected: 0), Max: %d (expected: 999)\n", min_result, max_result);
    
    if (min_result == 0 && max_result == 999) {
        printf("SUCCESS: CudaTuple reducer works!\n");
    } else {
        printf("FAILED: Got wrong values\n");
    }
    
    return 0;
}
