// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "ctx_allocate_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

inline void ensure_ctx_alloc_init() {
    static bool ctx_alloc_initialized = false;

    if (!ctx_alloc_initialized) {
        andes_test_init_global_allocator(512ULL * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        ctx_alloc_initialized = true;
    }
}

// Allocate from smem, write a value, read it back
struct AllocAndWrite {
    int* output;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        int* ptr = (int*)ctx.allocate(sizeof(int));
        *ptr = input * 2;
        output[0] = *ptr;
        return wrap(*ptr);
    }
};

struct SumReducerU32 {
    __device__ uint32_t accumulate(uint32_t* acc, uint32_t value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static uint32_t get_default() {
        return 0;
    }
};

int test_ctx_allocate_basic() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(AllocAndWrite{d_output})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit(7);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    return (result == 14) ? TEST_SUCCESS : TEST_FAILURE;
}

// Two allocations in the same transform
struct AllocTwice {
    int* output;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        int* a = (int*)ctx.allocate(sizeof(int));
        int* b = (int*)ctx.allocate(sizeof(int));
        *a = input;
        *b = input * 3;
        output[0] = *a + *b;
        return wrap(*a + *b);
    }
};

int test_ctx_allocate_multiple() {
    ensure_ctx_alloc_init();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    int* d_output;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    auto f = flow(executor)
        .transform(AllocTwice{d_output})
        .reduce(ReducerWrapper<SumReducerU32>{});

    auto handle = f.finalize_with_result().submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_output);
    TestExecutor::free_on_device(executor);
    // 5 + 5*3 = 20
    return (result == 20) ? TEST_SUCCESS : TEST_FAILURE;
}
