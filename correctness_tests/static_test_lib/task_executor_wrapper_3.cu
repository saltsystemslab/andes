#include "task_executor_wrapper.h"
#include <andes/core/task_executor.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/core/flow.cuh>
#include <andes/utils/andes_assert.cuh>


using namespace andes;

using namespace andes;

// Shared allocator initialization
static bool allocator_initialized = false;

void ensure_allocator_initialized_executor_3() {
    if (!allocator_initialized) {
        printf("Initializing allocator...\n");
        // Removed - using andes_assert now
        andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("ERROR during allocator init: %s\n", cudaGetErrorString(err));
        }
        
        allocator_initialized = true;
        printf("Allocator initialized\n");
    } else {
        printf("Allocator already initialized\n");
    }
}

struct TestTask : public GpuTaskBase {
    int* result;
    int value;
    
    __host__ __device__ TestTask(int* r = nullptr, int v = 0, uint32_t n = 1) 
        : GpuTaskBase(n), result(r), value(v) {}
    
    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (result != nullptr) {
            atomicAdd(result, value);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
};

struct RecursiveTask : public GpuTaskBase {
    int* result;
    int depth_counter;
    int max_depth;
    TestExecutor* executor;
    uint32_t round;
    
    __host__ __device__ RecursiveTask(int* r = nullptr, int max = 5, uint32_t n = 1, TestExecutor* exec = nullptr, uint32_t rnd = 0)
        : GpuTaskBase(n), result(r), depth_counter(1), max_depth(max), executor(exec), round(rnd) {}

    __host__ __device__ RecursiveTask(int* r, int depth, int max, uint32_t n, TestExecutor* exec, uint32_t rnd)
        : GpuTaskBase(n), result(r), depth_counter(depth), max_depth(max), executor(exec), round(rnd) {}
    
    __device__ bool run(smem_allocator alloc, uint32_t exec_round, uint64_t tid, uint32_t block_id = 0) override {
        int current_depth = depth_counter;
        atomicAdd(result, 1);
        
        if (current_depth < max_depth) {
            andes_assert(executor != nullptr, "Executor is null in RecursiveTask\n");
            RecursiveTask* child = (RecursiveTask*)andes::global_malloc(sizeof(RecursiveTask));
            andes_assert(child != nullptr, "Failed to allocate recursive task");
            new (child) RecursiveTask(result, depth_counter+1, max_depth, 1, executor, exec_round);
            executor->submit(child, exec_round);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override { return true; }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
};

struct DeferredTask : public GpuTaskBase {
    int* result;
    int value;
    
    __host__ __device__ DeferredTask(int* r = nullptr, int v = 0, uint32_t n = 1)
        : GpuTaskBase(n), result(r), value(v) {}
    
    __device__ bool run(smem_allocator alloc, uint32_t round, uint64_t tid, uint32_t block_id = 0) override {
        if (result != nullptr) {
            atomicAdd(result, value);
        }
        return true;
    }
    
    __device__ void destroy() override {}
    __device__ bool ready() const override {
        return true;  // Always ready - deferred tasks should make progress
    }
    
    __device__ void set_metadata_slot(size_t slot, void* ptr) override {}
    __device__ void* get_metadata_slot(size_t slot) const override { return nullptr; }
    __device__ GpuTaskBase* copy_to_device() override { return nullptr; }
};

using TestExecutor = Executor<GpuTaskBase*, TestContext>;
using RecursiveExecutor = Executor<GpuTaskBase*, TestContext>;

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const { return wrap(x + 1); }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const { return wrap(x * 2); }
};

struct AddTwoInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& a, const int& b) const { 
        return wrap(a + b); 
    }
};

struct AddTwoPairs {
    template<typename Context>
    __device__ CudaTuple<float, float> operator()(Context& ctx, const float& a1, const float& a2, 
                                                    const float& b1, const float& b2) const { 
        return wrap(a1 + b1, a2 + b2); 
    }
};

struct MakePair {
    template<typename Context>
    __device__ CudaTuple<float, float> operator()(Context& ctx, float x) const {
        return wrap(x, x * 2.0f);
    }
};

// Test operations for edge cases
struct MakeTriple {
    template<typename Context>
    __device__ CudaTuple<int, int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2, x * 3);
    }
};

struct AddThreeInts {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b, int c) const {
        return wrap(a + b + c);
    }
};

struct IntToFloat {
    template<typename Context>
    __device__ CudaTuple<float> operator()(Context& ctx, int x) const {
        return wrap(static_cast<float>(x));
    }
};

struct FloatToDouble {
    template<typename Context>
    __device__ CudaTuple<double> operator()(Context& ctx, float x) const {
        return wrap(static_cast<double>(x));
    }
};

struct MixedInputs {
    template<typename Context>
    __device__ CudaTuple<float> operator()(Context& ctx, int a, float b, float c) const {
        return wrap(static_cast<float>(a) + b + c);
    }
};

struct ExpandingFlowType {
    template<typename Context, typename... Args>
    __device__ CudaTuple<uint64_t, Args...> operator()(Context& ctx, Args... my_args) const {
        return wrap((uint64_t)1, my_args...);
    }
};

struct CompressingFlowType {
    template<typename Context, typename Arg2, typename... Args>
    __device__ CudaTuple<uint64_t, Args...> operator()(Context& ctx, uint64_t arg1, Arg2 arg2, Args... my_args) const {
        printf("Adding %lu and %lu\n", arg1, arg2);
        return wrap(arg1 + arg2, my_args...);  // Combine first two args
    }
};

__global__ void create_and_defer_task_kernel(TestExecutor* executor, int* result, int value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // Allocate and construct task on device using global_malloc
        DeferredTask* task = (DeferredTask*)andes::global_malloc(sizeof(DeferredTask));
        new (task) DeferredTask(result, value, 1);
        
        // Defer the task
        executor->defer(task);
    }
}

int test_executor_defer_mechanism() {
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    // Create and defer task entirely on device
    create_and_defer_task_kernel<<<1, 1>>>(executor, d_result, 42);
    cudaDeviceSynchronize();
    
    // Launch executor - should drain holder queue and execute the task
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Result after defer: %d (expected 42)\n", result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (result == 42) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_future_chaining() {
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // First flow: x + 1
    auto flow1 = flow(executor).transform(AddOne{});
    auto finalized1 = flow1.finalize_with_result();
    
    // Second flow: takes result from first flow, multiplies by 2
    auto flow2 = flow(executor).transform(MultiplyTwo{});
    auto finalized2 = flow2.finalize_with_result();
    
    // Submit first flow with input 5
    printf("Submitting flow1 with input 5\n");
    auto handle1 = finalized1.submit(5);
    
    // Submit second flow with handle1 as input (will defer until handle1 is ready)
    printf("Submitting flow2 with handle1 as input\n");
    auto handle2 = finalized2.submit(handle1);
    
    // Launch executor - should process both flows
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    // Get results
    int result1 = handle1.get().template get<0>();
    int result2 = handle2.get().template get<0>();
    
    printf("Flow1 result: %d (expected 6: 5+1)\n", result1);
    printf("Flow2 result: %d (expected 12: 6*2)\n", result2);
    
    TestExecutor::free_on_device(executor);
    
    return (result1 == 6 && result2 == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_future_multiple_dependencies() {
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create two flows that produce single values
    auto flow1 = flow(executor).transform(AddOne{});
    auto finalized1 = flow1.finalize_with_result();
    
    auto flow2 = flow(executor).transform(MultiplyTwo{});
    auto finalized2 = flow2.finalize_with_result();
    
    // Create a flow that takes two inputs and adds them
    auto flow3 = flow(executor).transform(AddTwoInts{});
    auto finalized3 = flow3.finalize_with_result();
    
    // Submit first two flows
    printf("Submitting flow1 with input 5\n");
    auto handle1 = finalized1.submit(5);  // Result: 6
    
    printf("Submitting flow2 with input 3\n");
    auto handle2 = finalized2.submit(3);  // Result: 6
    
    // Submit third flow with both handles as inputs (will defer until both ready)
    printf("Submitting flow3 with handle1 and handle2 as inputs\n");
    auto handle3 = finalized3.submit(handle1, handle2);
    
    // Launch executor
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    // Get results
    int result1 = handle1.get().template get<0>();
    int result2 = handle2.get().template get<0>();
    int result3 = handle3.get().template get<0>();
    
    printf("Flow1 result: %d (expected 6: 5+1)\n", result1);
    printf("Flow2 result: %d (expected 6: 3*2)\n", result2);
    printf("Flow3 result: %d (expected 12: 6+6)\n", result3);
    
    TestExecutor::free_on_device(executor);
    
    return (result1 == 6 && result2 == 6 && result3 == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_future_multi_value_dependencies() {
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Create flows that produce pairs of floats
    auto pair_flow = flow(executor).transform(MakePair{});
    auto finalized_pair = pair_flow.finalize_with_result();
    
    // Create a flow that takes two pairs and adds them element-wise
    auto add_pairs_flow = flow(executor).transform(AddTwoPairs{});
    auto finalized_add = add_pairs_flow.finalize_with_result();
    
    // Submit two flows that produce pairs
    printf("Submitting pair flow 1 with input 2.0\n");
    auto handle1 = finalized_pair.submit(2.0f);  // Result: (2.0, 4.0)
    
    printf("Submitting pair flow 2 with input 3.0\n");
    auto handle2 = finalized_pair.submit(3.0f);  // Result: (3.0, 6.0)
    
    // Submit flow that adds the pairs (will defer until both ready)
    printf("Submitting add_pairs flow with both handles\n");
    auto handle3 = finalized_add.submit(handle1, handle2);
    
    // Launch executor
    launch_executor(executor, 0);
    cudaDeviceSynchronize();
    
    // Get results
    auto result1 = handle1.get();
    auto result2 = handle2.get();
    auto result3 = handle3.get();
    
    float r1_a = result1.template get<0>();
    float r1_b = result1.template get<1>();
    float r2_a = result2.template get<0>();
    float r2_b = result2.template get<1>();
    float r3_a = result3.template get<0>();
    float r3_b = result3.template get<1>();
    
    printf("Flow1 result: (%.1f, %.1f) expected (2.0, 4.0)\n", r1_a, r1_b);
    printf("Flow2 result: (%.1f, %.1f) expected (3.0, 6.0)\n", r2_a, r2_b);
    printf("Flow3 result: (%.1f, %.1f) expected (5.0, 10.0)\n", r3_a, r3_b);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r1_a == 2.0f && r1_b == 4.0f &&
                    r2_a == 3.0f && r2_b == 6.0f &&
                    r3_a == 5.0f && r3_b == 10.0f);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Test: Triple-value future (3 results from one operation)
int test_future_triple_value() {
    printf("\n=== Testing Triple-Value Future ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Flow that produces triple
    auto triple_flow = flow(executor).transform(MakeTriple{});
    auto finalized_triple = triple_flow.finalize_with_result();
    
    // Flow that consumes triple
    auto add_flow = flow(executor).transform(AddThreeInts{});
    auto finalized_add = add_flow.finalize_with_result();
    
    // Submit triple producer
    auto handle1 = finalized_triple.submit(5);  // Result: (5, 10, 15)
    
    // Submit consumer with triple as input
    auto handle2 = finalized_add.submit(handle1);  // Result: 5+10+15 = 30
    
    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = handle1.get();
    auto result2 = handle2.get();
    
    int r1_a = result1.template get<0>();
    int r1_b = result1.template get<1>();
    int r1_c = result1.template get<2>();
    int r2 = result2.template get<0>();
    
    printf("Triple result: (%d, %d, %d) expected (5, 10, 15)\n", r1_a, r1_b, r1_c);
    printf("Sum result: %d expected 30\n", r2);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r1_a == 5 && r1_b == 10 && r1_c == 15 && r2 == 30);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Test: Mixed single and multi-value futures
int test_future_mixed_values() {
    printf("\n=== Testing Mixed Single and Multi-Value Futures ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Single-value flow
    auto single_flow = flow(executor).transform(AddOne{});
    auto finalized_single = single_flow.finalize_with_result();
    
    // Pair-value flow
    auto pair_flow = flow(executor).transform(MakePair{});
    auto finalized_pair = pair_flow.finalize_with_result();
    
    // Mixed input flow: takes int, float, float
    auto mixed_flow = flow(executor).transform(MixedInputs{});
    auto finalized_mixed = mixed_flow.finalize_with_result();
    
    // Submit flows
    auto handle1 = finalized_single.submit(10);  // Result: 11
    auto handle2 = finalized_pair.submit(2.0f);  // Result: (2.0, 4.0)
    
    // Submit mixed flow with single + pair futures
    auto handle3 = finalized_mixed.submit(handle1, handle2);  // Result: 11 + 2.0 + 4.0 = 17.0
    
    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = handle1.get();
    auto result2 = handle2.get();
    auto result3 = handle3.get();
    
    int r1 = result1.template get<0>();
    float r2_a = result2.template get<0>();
    float r2_b = result2.template get<1>();
    float r3 = result3.template get<0>();
    
    printf("Single result: %d expected 11\n", r1);
    printf("Pair result: (%.1f, %.1f) expected (2.0, 4.0)\n", r2_a, r2_b);
    printf("Mixed result: %.1f expected 17.0\n", r3);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r1 == 11 && r2_a == 2.0f && r2_b == 4.0f && r3 == 17.0f);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Test: Type transformation chain (int -> float -> double)
int test_future_type_chain() {
    printf("\n=== Testing Type Transformation Chain ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // int -> float flow
    auto int_to_float_flow = flow(executor).transform(IntToFloat{});
    auto finalized_int_to_float = int_to_float_flow.finalize_with_result();
    
    // float -> double flow
    auto float_to_double_flow = flow(executor).transform(FloatToDouble{});
    auto finalized_float_to_double = float_to_double_flow.finalize_with_result();
    
    // Submit chain
    auto handle1 = finalized_int_to_float.submit(42);  // int 42 -> float 42.0
    auto handle2 = finalized_float_to_double.submit(handle1);  // float 42.0 -> double 42.0
    
    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = handle1.get();
    auto result2 = handle2.get();
    
    float r1 = result1.template get<0>();
    double r2 = result2.template get<0>();
    
    printf("Int->Float result: %.1f expected 42.0\n", r1);
    printf("Float->Double result: %.1f expected 42.0\n", r2);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r1 == 42.0f && r2 == 42.0);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}



int test_future_expansion() {
    printf("\n=== Testing Future auto expansion based on variadic inputs ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Single-value flow
    auto expanding_flow = flow(executor).transform(ExpandingFlowType{});
    auto finalized_expanding = expanding_flow.finalize_with_result();

    auto handle1 = finalized_expanding.submit(1ULL);

    auto handle2 = finalized_expanding.submit(handle1);
    
    // Submit mixed flow with single + pair futures
    auto handle3 = finalized_expanding.submit(handle2);  
    
    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = handle1.get();
    auto result2 = handle2.get();
    auto result3 = handle3.get();
    
    uint64_t r0 = result3.template get<0>();
    uint64_t r1 = result3.template get<1>();
    uint64_t r2 = result3.template get<2>();
    uint64_t r3 = result3.template get<3>();
    
    printf("Results:  %lu %lu %lu %lu\n", r0,r1,r2,r3);
    printf("Expected: %lu %lu %lu %lu\n", 1ULL, 1ULL, 1ULL, 1ULL);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r0 == 1ULL && r1 == 1ULL && r2 == 1ULL && r3 == 1ULL);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_deferred_handle() {
    printf("\n=== Testing Future handling when run in a loop ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Single-value flow
    auto expanding_flow = flow(executor).transform(ExpandingFlowType{});
    auto finalized_expanding = expanding_flow.finalize_with_result();

    auto compressing_flow = flow(executor).transform(CompressingFlowType{});

    auto finalized_compressing = compressing_flow.finalize_with_result();

    // Keep all handles alive to prevent device futures from being freed
    auto h0 = finalized_expanding.submit((uint64_t)1);
    
    auto h1 = finalized_expanding.submit(h0);
    auto h2 = finalized_compressing.submit(h1);
    auto h3 = finalized_compressing.submit(h2);
    auto h4 = finalized_expanding.submit(h3);
    
    auto h5 = finalized_expanding.submit(h4);
    auto h6 = finalized_compressing.submit(h5);
    auto h7 = finalized_compressing.submit(h6);
    auto h8 = finalized_expanding.submit(h7);

    auto final_handle = finalized_compressing.submit(h8);

    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = final_handle.get();

    
    uint64_t r0 = result1.template get<0>();

    
    printf("Results:  %lu\n", r0);
    printf("Expected: %lu\n", 6ULL);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r0 == 6ULL);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_looped_handle() {
    printf("\n=== Testing Future handling when run in a loop ===\n");
    ensure_allocator_initialized_executor_3();
    
    const uint32_t n_queues = 2;
    const uint32_t tasks_per_queue = 50;
    const uint64_t blocks_in_pool = 5;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Single-value flow
    auto expanding_flow = flow(executor).transform(ExpandingFlowType{});
    auto finalized_expanding = expanding_flow.finalize_with_result();

    auto compressing_flow = flow(executor).transform(CompressingFlowType{});

    auto finalized_compressing = compressing_flow.finalize_with_result();

    // Keep all handles alive to prevent device futures from being freed
    auto h0 = finalized_expanding.submit((uint64_t)1);


    for (uint i = 0; i < 100; i++){
        auto h1 = finalized_compressing.submit(h0);
        h0 = finalized_expanding.submit(h1);
    }
    auto h1 = finalized_compressing.submit(h0);

    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result1 = h1.get();

    
    uint64_t r0 = result1.template get<0>();

    
    printf("Results:  %lu\n", r0);
    printf("Expected: %lu\n", 102ULL);
    
    TestExecutor::free_on_device(executor);
    
    bool success = (r0 == 102ULL);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
