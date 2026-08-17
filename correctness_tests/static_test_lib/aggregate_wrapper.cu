// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "aggregate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <gpu_error/log.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;


inline void ensure_allocator_aggregate() {
    static bool allocator_initialized = false;

    if (!allocator_initialized) {
        printf("Initializing allocator...\n");
        // Removed gpu_error::init_gpu_log - using andes_assert now
        andes_test_init_global_allocator(16ULL * 1024 * 1024 * 1024, 42);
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

// Simple lambda that passes through an int
struct PassThrough {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

// Lambda that prints the vector size
struct PrintVectorSize {
    template<typename Context, typename Vector>
    __host__ __device__ CudaTuple<> operator()(Context& ctx, Vector* vec) const {
        #ifdef __CUDA_ARCH__
        printf("Vector size: %lu\n", vec->size());
        #endif
        return wrap();
    }
};

// Lambda that returns a pair
struct MakePair {
    template<typename Context>
    __host__ __device__ CudaTuple<int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2);
    }
};

// Lambda that passes through a pair
struct PassThroughPair {
    template<typename Context>
    __host__ __device__ CudaTuple<int, int> operator()(Context& ctx, int a, int b) const {
        return wrap(a, b);
    }
};

// Lambda that prints pairs from vector
struct PrintPairs {
    template<typename Context, typename Vector>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        #ifdef __CUDA_ARCH__
        printf("Vector has %lu pairs:\n", vec->size());
        for (size_t i = 0; i < vec->size(); i++) {
            auto pair = (*vec)[i];
            printf("  [%lu]: (%d, %d)\n", i, pair.template get<0>(), pair.template get<1>());
        }
        #endif
        return wrap(vec->size());
    }
};


struct ForEachDimsQuadratic {
    template<typename Context>
    __device__ auto operator()(Context& ctx, int fanout) const {
        return DIMS<2>(fanout, fanout);  // Dynamic: spawn parent_tid children (min 1)
    }
};

struct MakePairQuad {
    template<typename Context>
    __host__ __device__ auto operator()(Context& ctx, int fanout) const {

        auto dims = ctx.get_coords();

        return wrap(dims[0], dims[1]);
    }
};

// ── Element-identity / empty-input coverage ───────────────────────────────
// The existing aggregate tests only confirm execution completes (or print the
// size on device); none assert the *contents*. These do, by summing the
// aggregated multiset on device and returning it via finalize_with_result().
struct GenN {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const { return DIMS<1>(n); }
};
struct TidU64 {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, int n) const {
        return wrap((uint64_t)ctx.get_task_id());  // 0-based child index
    }
};
struct PassU64 {
    template<typename Context>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        return wrap(x);
    }
};
struct DropAll {
    template<typename Context>
    __host__ __device__ bool operator()(Context& ctx, uint64_t x) const { return false; }
};
// Sum the aggregated vector on the single downstream join task. Mirrors
// PrintPairs' Vector* access + __CUDA_ARCH__ guard so the finalize type-tracer
// (which probes on host) never dereferences the vector.
struct SumVectorU64 {
    template<typename Context, typename Vector>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        uint64_t s = 0;
        #ifdef __CUDA_ARCH__
        for (size_t i = 0; i < vec->size(); i++) {
            auto elem = (*vec)[i];
            s += (uint64_t)elem.template get<0>();
        }
        #endif
        return wrap(s);
    }
};
struct SizeVectorU64 {
    template<typename Context, typename Vector>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        uint64_t n = 0;
        #ifdef __CUDA_ARCH__
        n = (uint64_t)vec->size();
        #endif
        return wrap(n);
    }
};

// Aggregate values [0, N), sum them on device, and check against the closed
// form N*(N-1)/2. A dropped/duplicated element changes the sum, so this
// verifies the aggregated multiset — not just its size.
int test_aggregate_element_identity() {
    ensure_allocator_aggregate();
    const int N = 100000;
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto finalized = flow(executor)
        .for_each(GenN{})
        .transform(TidU64{})
        .aggregate(PassU64{})
        .transform(SumVectorU64{})
        .finalize_with_result();
    auto handle = finalized.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    const uint64_t expected = (uint64_t)N * (uint64_t)(N - 1) / 2;
    bool success = (value == expected);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Filter drops every element, so aggregate must produce an empty vector (size
// 0) without crashing — the empty-input edge the existing tests never hit.
int test_aggregate_empty_input() {
    ensure_allocator_aggregate();
    const int N = 4096;
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    auto finalized = flow(executor)
        .for_each(GenN{})
        .transform(TidU64{})
        .filter(DropAll{})
        .aggregate(PassU64{})
        .transform(SizeVectorU64{})
        .finalize_with_result();
    auto handle = finalized.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    bool success = (value == 0ULL);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Test: Create a simple flow with aggregate
int test_aggregate_simple() {
    printf("\n=== Testing Simple Aggregate ===\n");
    ensure_allocator_aggregate();
    
    // Create flow with transform and aggregate
    // auto test_flow = flow(executor)
    //     .transform(PassThrough{})
    //     .aggregate(PassThrough{})
    //     .transform(PrintVectorSize{});
    
    printf("Flow created successfully\n");
    
    return TEST_SUCCESS;
}

// Test: Execute aggregate flow
int test_aggregate_execution() {
    printf("\n=== Testing Aggregate Execution ===\n");
    ensure_allocator_aggregate();
    
    // Setup executor
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }
    
    // Create flow
    auto test_flow = flow(executor)
        .transform(PassThrough{})
        .aggregate(PassThrough{})
        .transform(PrintVectorSize{});
    
    auto finalized = test_flow.finalize();
    
    // Submit task
    int input = 42;
    finalized.submit(input);
    
    // Execute
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }
    
    // printf("Aggregate execution completed\n");
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Test: Aggregate with tuple types
int test_aggregate_tuples() {
    printf("\n=== Testing Aggregate with Tuples ===\n");
    
    ensure_allocator_aggregate();
    
    // Setup executor
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }
    
    // Create flow that aggregates tuples
    auto test_flow = flow(executor)
        .transform(MakePair{})
        .aggregate(PassThroughPair{})
        .transform(PrintPairs{});
    
    auto finalized = test_flow.finalize();
    
    // // Submit task
    int input = 42;
    finalized.submit(input);
    
    // // Execute
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }
    
    // printf("Aggregate tuples test completed\n");
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

int test_aggregate_tuples_dynamic(int for_each_fanout) {
    printf("\n=== Testing Aggregate with Tuples ===\n");
    
    ensure_allocator_aggregate();
    
    // Setup executor
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }
    
    // Create flow that aggregates tuples
    auto test_flow = flow(executor)
        .for_each(ForEachDimsQuadratic{})
        .transform(MakePairQuad{})
        .aggregate(PassThroughPair{})
        .transform(PrintPairs{});
    
    auto finalized = test_flow.finalize_with_result();
    
    // // Submit task
    auto handle = finalized.submit(for_each_fanout);
    
    // // Execute
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    
    // printf("Aggregate tuples test completed\n");
    TestExecutor::free_on_device(executor);

    if (for_each_fanout*for_each_fanout == result){
        return TEST_SUCCESS;
    } else {
        return TEST_FAILURE;
    }
}


// Filter that keeps pairs whose first coord is even. Placed immediately
// before .aggregate() so the two operations fuse into one group.
struct KeepFirstEven {
    template<typename Context>
    __host__ __device__ bool operator()(Context& ctx, int a, int b) const {
        return (a % 2) == 0;
    }
};

// Regression: a filter fused immediately before .aggregate(). Unlike
// aggregate_by_key (count-based finalize), plain aggregate uses a one-shot
// CAS finalize, so it must tolerate filtered-out tasks. for_each spawns
// fanout*fanout pairs (dims[0], dims[1]); we keep pairs with even dims[0].
// Surviving count = (#even in [0,fanout)) * fanout.
int test_aggregate_with_filter(int for_each_fanout) {
    ensure_allocator_aggregate();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }

    auto test_flow = flow(executor)
        .for_each(ForEachDimsQuadratic{})
        .transform(MakePairQuad{})
        .filter(KeepFirstEven{})
        .aggregate(PassThroughPair{})
        .transform(PrintPairs{});

    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(for_each_fanout);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    TestExecutor::free_on_device(executor);

    int even_count = (for_each_fanout + 1) / 2;  // #even in [0, fanout)
    uint64_t expected = (uint64_t)even_count * (uint64_t)for_each_fanout;
    return (result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// Simple struct to return one item (ignores input)
struct ReturnOne {
    template<typename Context, typename... Args>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Args... args) const {
        return wrap((uint64_t)1ULL);
    }
};

// Struct to pass through uint64_t
struct PassThroughU64 {
    template<typename Context>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        return wrap(x);
    }
};

// Struct to print vector size, release it, and return the size
struct PrintAndReturnSize {
    template<typename Context, typename Vector>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        uint64_t size = vec->size();
        #ifdef __CUDA_ARCH__
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            printf("Aggregate vector size: %lu\n", size);
        }
        // Release the vector to free memory
        vec->release();
        #endif
        return wrap(size);
    }
};

struct ForEachDims1000 {
    template<typename Context, typename... Args>
    __device__ auto operator()(Context& ctx, Args... args) const {
        return DIMS<1>(1000);
    }
};

// Test: Aggregate a billion items (1000x1000x1000)
int test_aggregate_billion() {
    printf("\n=== Testing Aggregate with 1 Billion Items ===\n");
    
    ensure_allocator_aggregate();
    
    // Setup executor with larger capacity
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000000;  // Need more capacity
    const uint64_t blocks_in_pool = 10000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }
    
    // Create flow: 1000x1000x1000 for_each -> return 1 -> aggregate -> print size
    auto test_flow = flow(executor)
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .transform(ReturnOne{})
        .aggregate(PassThroughU64{})
        .transform(PrintAndReturnSize{});
    
    auto finalized = test_flow.finalize_with_result();
    
    // Submit task
    auto handle = finalized.submit(0);
    
    // Execute
    printf("Launching tasks...\n");
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }
    
    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    
    printf("Expected: 1000000000, Got: %lu\n", result);
    
    TestExecutor::free_on_device(executor);
    
    return (result == 1000000000ULL) ? TEST_SUCCESS : TEST_FAILURE;
}


// Test: Two aggregates in one flow to verify source_index tracking
int test_aggregate_two_aggregates() {
    printf("\n=== Testing Two Aggregates in One Flow ===\n");
    
    ensure_allocator_aggregate();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }
    
    // Create flow with TWO aggregates
    // Flow: transform(MakePair) -> aggregate1 -> transform(PrintPairs) -> 
    //       transform(PassThrough) -> aggregate2 -> transform(PrintVectorSize)
    auto test_flow = flow(executor)
        .transform(MakePair{})           // index 0: int -> (int, int)
        .aggregate(PassThroughPair{})    // index 1: aggregate pairs
        .transform(PrintPairs{})         // index 2: print first aggregate
        .transform(PassThrough{})        // index 3: pass through size
        .aggregate(PassThroughU64{})     // index 4: aggregate sizes
        .transform(PrintAndReturnSize{}); // index 5: print second aggregate
    
    auto finalized = test_flow.finalize_with_result();
    
    // Submit task
    int input = 42;
    auto handle = finalized.submit(input);
    
    // Execute
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }
    
    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    
    printf("Two aggregates test: final result=%lu (should be 1)\n", result);
    
    TestExecutor::free_on_device(executor);
    
    // We should have 1 pair in first aggregate, then 1 size in second aggregate
    return (result == 1) ? TEST_SUCCESS : TEST_FAILURE;
}
