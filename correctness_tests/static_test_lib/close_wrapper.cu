// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "close_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*>;


inline void ensure_allocator_close() {
    static bool close_allocator_initialized = false;

    if (!close_allocator_initialized) {
        printf("Initializing allocator...\n");
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("ERROR during allocator init: %s\n", cudaGetErrorString(err));
        }

        close_allocator_initialized = true;
        printf("Allocator initialized\n");
    }
}

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint64_t input) const {
        return DIMS<1>(input);
    }
};

struct IncrementValue {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t id) const {
        return wrap(ctx.get_task_id() + 1);
    }
};

struct MultiplyByTwo {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t value) const {
        return wrap(value * 2);
    }
};

struct DecrementFirst {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t value) const {
        return wrap(value - 1);
    }
};

struct IsPositive {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t value) const {
        return value > 0;
    }
};

struct IsEven {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t id) const {
        return (id % 2) == 0;
    }
};

struct IsZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t id) const {
        return id == 1;
    }
};

// Test 1: Billion tasks with close
extern "C" void test_close_billion_tasks(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .close()
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(1'000'000'000ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    printf("Final value is %lu\n", final_value);
    *result = (final_value > 0 && final_value < 1'000'000'000ULL * 2) ? 1 : 0;

    TestExecutor::free_on_device(executor);
}

// Test 2: Multiple for_each loops with close
extern "C" void test_close_multiple_loops(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})   // post-for_each: get_task_id() is valid here
        .close()
        .for_each(GenerateRange{})
        .transform(MultiplyByTwo{})
        .close()
        // post-close: a single consolidated task with no for_each coordinate,
        // so operate on the value (MultiplyByTwo), not get_task_id().
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(1000ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    *result = (final_value > 0) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// Test 3: Close with subflow
extern "C" void test_close_with_subflow(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto subflow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .close()
        .transform(MultiplyByTwo{});
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(subflow)
        .close()
        // post-close: single consolidated task, no for_each coordinate -> use
        // the value (MultiplyByTwo), not get_task_id().
        .transform(MultiplyByTwo{});

    auto future = test_flow.finalize_with_result().submit(100ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    *result = (final_value > 0) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// Test 4: Close with while loop
extern "C" void test_close_with_while_loop(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto loop_body = flow(executor)
        .for_each(GenerateRange{})
        .transform(DecrementFirst{})
        .close();
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .close()
        .while_loop(IsPositive{}, loop_body)
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(10ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    *result = (final_value == 0) ? 1 : 0;  // Should decrement to 0
    TestExecutor::free_on_device(executor);
}

// Test 5: Close with 50% filter
extern "C" void test_close_with_filter_50_percent(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .filter(IsEven{})  // Filter out odd IDs - 50% pass
        .close()
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(1000ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    // Should be an even ID + 1, then * 2
    // Result should be even (since (even + 1) * 2 is even)
    *result = (final_value > 0 && final_value % 2 == 0) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// Test 6: Close with filter leaving only one thread
extern "C" void test_close_with_single_thread_filter(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .filter(IsZero{})  // Only thread 0 passes
        .close()
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(1000ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    // Only thread 0 passes filter, so result should be (0 + 1) * 2 = 2
    *result = (final_value == 2) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// Test 7: Close with BlockSize=32
extern "C" void test_close_with_block_size_32(int* result) {
    ensure_allocator_close();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    
    auto test_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(IncrementValue{})
        .close<32>()  // BlockSize=32
        .transform(MultiplyByTwo{});
    
    auto future = test_flow.finalize_with_result().submit(1000ULL);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t final_value = future.get();
    // Thread 0 should win, result should be (0 + 1) * 2 = 2
    *result = (final_value == 2) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}
