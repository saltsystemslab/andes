#include "subflow_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// Helper to ensure allocator is initialized
static void ensure_subflow_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes::init_global_allocator(8ULL*1024*1024*1024, 42);
        
        #ifdef NDEBUG
        // Release mode: default stack size is fine
        #else
        // Debug mode: increase stack size to prevent overflow
        size_t stack_size = 0;
        cudaDeviceGetLimit(&stack_size, cudaLimitStackSize);
        printf("Default CUDA stack size: %zu bytes\n", stack_size);
        
        // Increase to 16KB for debug builds (default is usually 1KB)
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        cudaDeviceGetLimit(&stack_size, cudaLimitStackSize);
        printf("Increased CUDA stack size to: %zu bytes\n", stack_size);
        #endif
        
        initialized = true;
    }
}

// Simple operations for testing
struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyByTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x * 2);
    }
};

struct CaptureResult {
    int* result_ptr;
    
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

// Reduce operations
struct SumReducer {
    int sum = 0;
    bool finalized = false;
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    
    __device__ int get_result() const {
        return sum;
    }
    
    __device__ static int default_value() {
        return 0;
    }
    
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int start) const {
        return DIMS<1>(10);  // Generate 2 items for debugging
    }
};

struct vecFanOut {
    template<typename Ctx, typename vectorType>
    __device__ DIMS<1> operator()(Ctx& ctx, vectorType *vec) const {
        return DIMS<1>(vec->get_size());  // Generate 10 items
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int start) const {
        return wrap(ctx.get_task_id()+1);
    }
};

// Simple lambda that passes through an int
struct PassThrough {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

// Simple lambda that passes through an int
struct ReadVector {
    template<typename Context, typename vectorType>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, vectorType * vector) const {
        
        uint64_t tid = ctx.get_task_id();

        return wrap((*vector)[tid].template get<0>());
    }
};


int test_subflow_basic() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Allocate result on device
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    // Create a subflow: x -> x+1 -> x*2
    auto subflow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyByTwo{});
    
    // Create main flow that uses the subflow
    // Input: 5 -> subflow(5) -> (5+1)*2 = 12 -> capture
    auto main_flow = flow(executor)
        .subflow(subflow_chain)
        .transform(CaptureResult{d_result});
    
    auto finalized_main = main_flow.finalize();
    
    // Submit with input value 5
    finalized_main.submit(5);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Check result
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = (h_result == 12);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_with_result() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow: x -> x+1 -> x*2
    auto subflow_chain = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyByTwo{});
    
    // Create main flow that uses the subflow and returns result
    auto main_flow = flow(executor)
        .subflow(subflow_chain);
    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with input value 10
    auto handle = finalized_main.submit(10);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result.template get<0>();
    
    bool success = (value == 22);  // (10+1)*2 = 22
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_nested() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Allocate result on device
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    // Create inner subflow: x -> x+1
    auto inner_subflow = flow(executor)
        .transform(AddOne{});
    
    // Create outer subflow: x -> inner(x) -> x*2
    auto outer_subflow = flow(executor)
        .subflow(inner_subflow)
        .transform(MultiplyByTwo{});
    
    // Create main flow
    auto main_flow = flow(executor)
        .subflow(outer_subflow)
        .transform(CaptureResult{d_result});
    
    auto finalized_main = main_flow.finalize();
    
    // Submit with input value 3
    finalized_main.submit(3);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Check result
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    bool success = (h_result == 8);  // (3+1)*2 = 8
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_subflow_reduce() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow with reduce: generate range -> reduce sum
    auto subflow_chain = flow(executor)
        .for_each(GenerateRange{})  // Generate 0-9
        .reduce(SumReducer{});
    
    // Create main flow that uses the subflow
    auto main_flow = flow(executor)
        .subflow(subflow_chain);
    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with start value 0
    auto handle = finalized_main.submit(1);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result.template get<0>();
    
    bool success = (value == 10);
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}


int test_subflow_complicated() {
    ensure_subflow_allocator_initialized();
    
    const uint32_t n_queues = 15;
    const uint32_t tasks_per_queue = 10000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create a subflow with reduce: generate range -> reduce sum
    auto innermost_flow_chain = flow(executor)
        .for_each(GenerateRange{})  
        .reduce(SumReducer{});

    auto middle_chain = flow(executor)
                    .for_each(GenerateRange{})
                    .transform(GetTid{}) // Generate 1-10
                    .subflow(innermost_flow_chain)
                    .aggregate(PassThrough{});
    
    // Create main flow that uses the subflow
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .subflow(middle_chain) //result is 10 vectors of aggregate results
        .for_each(vecFanOut{})
        .transform(ReadVector{})
        .reduce(SumReducer{});

    
    auto finalized_main = main_flow.finalize_with_result();
    
    // Submit with start value 0
    auto handle = finalized_main.submit(1);
    
    // Execute tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Get result
    auto result = handle.get();
    int value = result.template get<0>();

    printf("Value is %d\n", value);
    
    bool success = (value == 5500);
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
