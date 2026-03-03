#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint32_t input) const {
        return DIMS<1>(input);
    }
};

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int id) const {
        return wrap(id + 1);
    }
};

struct PrintOnce {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int value) const {
        printf("PrintOnce executed with value: %d\n", value);
        return wrap(value * 2);
    }
};

int main() {
    printf("Testing .close() operation\n");

    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'00, 10'000, 1024);
    
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(AddOne{})
        .close()  // Synchronize and pick one thread
        .transform(PrintOnce{});  // Should execute only once
    
    auto future = test_flow.finalize_with_result().submit(100);
    executor->launch_tasks();

    cudaDeviceSynchronize();
    
    auto result = future.get();
    int final_value = result.template get<0>();
    
    printf("Final result: %d\n", final_value);
    printf("SUCCESS: .close() executed!\n");
    
    return 0;
}
