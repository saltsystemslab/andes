#include "while_loop_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static bool allocator_initialized = false;

void ensure_allocator_while_loop() {
    if (!allocator_initialized) {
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

        allocator_initialized = true;
        printf("Allocator initialized\n");
    }
}

// Decrement operation
struct Decrement {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x - 1);
    }
};

// Condition: continue while x > 0
struct GreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const {
        return x > 0;
    }
};

// Condition: first arg > 0 (for nested loop)
struct FirstArgGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int a, int b) const {
        return a > 0;
    }
};

// Store result
struct StoreResult {
    int* result_ptr;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

// Multi-arg: condition checks if sum > 0
struct SumGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int a, int b) const {
        return (a + b) > 0;
    }
};

// Multi-arg: decrement both values
struct DecrementBoth {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        return wrap(a - 1, b - 1);
    }
};

// Store pair result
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

// Multiply by 2
struct MultiplyTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x * 2);
    }
};

// Decrement by 3
struct DecrementThree {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x - 3);
    }
};

// Condition: x < 5
struct LessThanFive {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const {
        return x < 5;  // Continue while x < 5
    }
};

// Condition: first arg > 0
struct FirstGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int a, int b) const {
        return a > 0;
    }
};

// Outer loop body for nested test
struct OuterLoopBody {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        // Inner loop processes 'a' down to 0
        auto inner_body = flow(exec).transform(Decrement{});
        auto inner_loop = flow(exec).while_loop(GreaterThanZero{}, inner_body);
        auto finalized = inner_loop.finalize();
        finalized.submit(a);
        
        return wrap(0, b - 1);  // Reset a to 0, decrement b
    }
};

// Test: Basic while loop - countdown from 5 to 0
int test_while_loop_basic() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    // Loop body: decrement
    auto loop_body = flow(executor).transform(Decrement{});
    
    // Main flow: while x > 0, decrement
    auto main_flow = flow(executor)
        .while_loop(GreaterThanZero{}, loop_body)
        .transform(StoreResult{d_result});
    
    auto finalized = main_flow.finalize();
    finalized.submit(5);  // Start at 5
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("While loop basic: expected 0, got %d\n", h_result);
    return (h_result == 0) ? 1 : 0;
}

// Test: Multi-arg while loop
int test_while_loop_multi_arg() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_a;
    int* d_b;
    cudaMalloc(&d_a, sizeof(int));
    cudaMalloc(&d_b, sizeof(int));
    
    // Loop body: decrement both
    auto loop_body = flow(executor).transform(DecrementBoth{});
    
    // Main flow: while (a+b) > 0, decrement both
    auto main_flow = flow(executor)
        .while_loop(SumGreaterThanZero{}, loop_body)
        .transform(StorePair{d_a, d_b});
    
    auto finalized = main_flow.finalize();
    finalized.submit(3, 2);  // Start at (3, 2)
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_a, h_b;
    cudaMemcpy(&h_a, d_a, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_b, d_b, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_a);
    cudaFree(d_b);
    TestExecutor::free_on_device(executor);
    
    printf("While loop multi-arg: expected (0, -1), got (%d, %d)\n", h_a, h_b);
    return (h_a == 0 && h_b == -1) ? 1 : 0;
}

// Test: While loop that never executes (condition false from start)
int test_while_loop_never_executes() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    auto loop_body = flow(executor).transform(Decrement{});
    
    auto main_flow = flow(executor)
        .while_loop(GreaterThanZero{}, loop_body)
        .transform(StoreResult{d_result});
    
    auto finalized = main_flow.finalize();
    finalized.submit(0);  // Start at 0, condition false immediately
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("While loop never executes: expected 0, got %d\n", h_result);
    return (h_result == 0) ? 1 : 0;
}

// Test: While loop with single iteration
int test_while_loop_single_iteration() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    auto loop_body = flow(executor).transform(Decrement{});
    
    auto main_flow = flow(executor)
        .while_loop(GreaterThanZero{}, loop_body)
        .transform(StoreResult{d_result});
    
    auto finalized = main_flow.finalize();
    finalized.submit(1);  // Start at 1, one iteration: 1 -> 0
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("While loop single iteration: expected 0, got %d\n", h_result);
    return (h_result == 0) ? 1 : 0;
}

struct OuterBody {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        printf("OuterBody: received (%d, %d), returning (%d, %d)\n", a, b, a - 1, b);
        return wrap(a - 1, b);  // Decrement first arg
    }
};

// Debug versions with prints
struct DecrementBothDebug {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int a, int b) const {
        printf("  InnerBody: (%d, %d) -> (%d, %d)\n", a, b, a - 1, b - 1);
        return wrap(a - 1, b - 1);
    }
};

struct FirstGreaterThanZeroDebug {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int a, int b) const {
        bool result = a > 0;
        printf("OuterCondition: (%d, %d) -> %s\n", a, b, result ? "continue" : "exit");
        return result;
    }
};

struct InnerConditionDebug {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int a, int b) const {
        bool result = a > 0;
        printf("  InnerCondition: (%d, %d) -> %s\n", a, b, result ? "continue" : "exit");
        return result;
    }
};

// Test: Nested while loops
int test_while_loop_nested() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_result;
    cudaMalloc(&d_result, 2 * sizeof(int));  // Allocate space for 2 ints
    
    // Inner loop: decrement both args while first > 0
    auto inner_body = flow(executor).transform(DecrementBothDebug{});
    auto inner_loop = flow(executor).while_loop(InnerConditionDebug{}, inner_body);
    
    // Outer loop body: run inner loop, then decrement first arg
    auto outer_body = flow(executor)
        .subflow(inner_loop)
        .transform(OuterBody{});
    
    auto main_flow = flow(executor)
        .while_loop(FirstGreaterThanZeroDebug{}, outer_body)
        .transform(StorePair{d_result, d_result + 1});
    
    auto finalized = main_flow.finalize();
    finalized.submit(3, 5);  // Start with (3, 5)
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("While loop nested: expected -1, got %d\n", h_result);
    return (h_result == -1) ? 1 : 0;
}

// Test: While loop with subflow
int test_while_loop_with_subflow() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    auto subflow_chain = flow(executor).transform(MultiplyTwo{});

    auto loop_body = flow(executor)
        .subflow(subflow_chain)
        .transform(DecrementThree{});
    
    
    auto main_flow = flow(executor)
        .while_loop(LessThanFive{}, loop_body)
        .transform(StoreResult{d_result});
    
    auto finalized = main_flow.finalize();
    finalized.submit(4);  // 4*2-3=5, loop exits
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    printf("While loop with subflow: expected 5, got %d\n", h_result);
    return (h_result == 5) ? 1 : 0;
}

// Transform that takes int and returns (int, int)
struct MakePair {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int x) const {
        return wrap(x, 0);
    }
};

// Decrement first value
struct DecrementFirst {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, int x, int y) const {
        return wrap(x - 1, y + 1);
    }
};

// Test: Transform before while loop that changes argument types
// This tests the fusion fix - transform changes (int) -> (int, int)
// and while_condition must not be fused with the transform
int test_while_loop_transform_before() {
    ensure_allocator_while_loop();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return 0;
    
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
    
    printf("While loop transform before: expected (0, 5), got (%d, %d)\n", h_a, h_b);
    return (h_a == 0 && h_b == 5) ? 1 : 0;
}
