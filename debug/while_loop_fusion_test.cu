#include <andes/andes.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// Transform that takes int and returns (int, int)
struct MakePair {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int x) const {
        return wrap(x, 0);
    }
};

// While condition that takes (int, int)
struct FirstGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x, int y) const {
        return x > 0;
    }
};

// Loop body that decrements first value
struct DecrementFirst {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int x, int y) const {
        return wrap(x - 1, y + 1);
    }
};

struct StorePair {
    int* a_ptr;
    int* b_ptr;
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        *a_ptr = a;
        *b_ptr = b;
        return wrap(a, b);
    }
};

int main() {
    andes::init_global_allocator(8ULL*1024*1024*1024, 42);
    
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    int* d_result;
    cudaMalloc(&d_result, 2 * sizeof(int));
    
    auto loop_body = flow(executor).transform(DecrementFirst{});
    
    // Transform changes args from (int) to (int, int)
    // while_loop condition expects (int, int)
    auto main_flow = flow(executor)
        .transform(MakePair{})
        .while_loop(FirstGreaterThanZero{}, loop_body)
        .transform(StorePair{d_result, d_result + 1});
    
    auto finalized = main_flow.finalize();
    finalized.submit(5);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_a, h_b;
    cudaMemcpy(&h_a, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_b, d_result + 1, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("Result: (%d, %d) (expected (0, 5))\n", h_a, h_b);
    return (h_a == 0 && h_b == 5) ? 0 : 1;
}
