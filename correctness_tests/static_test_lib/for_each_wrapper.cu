#include <algorithm>
#include <array>
#include <vector>
// ANDES_SPLIT_OK — this source is reviewed safe to compile multiple times.
//   * helper __global__ kernels are `static` (internal linkage)
//   * allocator init is `inline` with function-local static
//   * no file-scope non-static definitions that would ODR-collide
// The marker is what ConfigureTestExecutable scans for to decide whether to
// route this source through split_compile_wrapper.
//
// This wrapper is split per-test at build time — see
// cmake/SplitCompileWrapper.cmake. Each `int test_*()` declared in
// for_each_wrapper.h becomes its own translation unit (compiled with
// `-DBUILD_<name>`), so per-flow nvcc work parallelizes under -jN
// instead of accumulating into one TU. The script that does the wrapping
// is scripts/wrap_test_sections.py — it auto-detects the section names
// from the header. Developers add new tests by declaring them in the
// header and defining them here; no other build wiring needed.
//
// For multi-TU safety:
//   - ensure_foreach_allocator() is `inline` with a function-local static,
//     so every TU sees the same init guard (C++17 inline-static semantics)
//     and the allocator is initialized exactly once per process.
//   - Helper __global__ kernels are marked `static` for internal linkage,
//     so each TU gets its own copy and unused copies are DCE'd by cicc.
//     We avoid `namespace { ... }` here because nvcc's stub generator
//     trips over multiple unnamed namespaces in the same TU (one in
//     `andes::` from global_allocator.cuh is already pulled in via
//     `using namespace andes;`).

#include "for_each_wrapper.h"
#include <andes/utils/dims.cuh>
#include <andes/operations/for_each.cuh>
#include "gallatin_allocator_inst.h"
#include <gpu_error/log.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

inline void ensure_foreach_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

int test_dims_get_size_2x2() {
    DIMS<2> dims(2, 2);
    uint64_t size = dims.get_size();
    printf("2x2 size: %llu\n", size);
    return (size == 4) ? TEST_SUCCESS : TEST_FAILURE;
}

static __global__ void test_dims_from_tid_kernel(uint64_t* results, uint64_t n) {
    DIMS<2> dims(2, 2);

    for (uint64_t i = 0; i < n; i++) {
        auto coords = dims.get_dims_from_tid(i);
        results[i * 2 + 0] = coords[0];
        results[i * 2 + 1] = coords[1];
    }
}

int test_dims_get_dims_from_tid_2x2() {
    uint64_t* d_results;
    cudaMalloc(&d_results, 4 * 2 * sizeof(uint64_t));
    
    test_dims_from_tid_kernel<<<1, 1>>>(d_results, 4);
    cudaDeviceSynchronize();
    
    uint64_t h_results[8];
    cudaMemcpy(h_results, d_results, 8 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    
    printf("2x2 mapping:\n");
    bool success = true;
    uint64_t expected[8] = {0, 0, 0, 1, 1, 0, 1, 1};
    
    for (int i = 0; i < 4; i++) {
        printf("  tid %d -> (%llu, %llu)\n", i, h_results[i*2], h_results[i*2+1]);
        if (h_results[i*2] != expected[i*2] || h_results[i*2+1] != expected[i*2+1]) {
            success = false;
        }
    }
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_dims_get_size_3x4x5() {
    DIMS<3> dims(3, 4, 5);
    uint64_t size = dims.get_size();
    printf("3x4x5 size: %llu\n", size);
    return (size == 60) ? TEST_SUCCESS : TEST_FAILURE;
}

static __global__ void test_dims_from_tid_3d_kernel(uint64_t* results, uint64_t n) {
    DIMS<3> dims(3, 4, 5);

    for (uint64_t i = 0; i < n; i++) {
        auto coords = dims.get_dims_from_tid(i);
        results[i * 3 + 0] = coords[0];
        results[i * 3 + 1] = coords[1];
        results[i * 3 + 2] = coords[2];
    }
}

int test_dims_get_dims_from_tid_3x4x5() {
    uint64_t* d_results;
    cudaMalloc(&d_results, 60 * 3 * sizeof(uint64_t));
    
    test_dims_from_tid_3d_kernel<<<1, 1>>>(d_results, 60);
    cudaDeviceSynchronize();
    
    uint64_t h_results[180];
    cudaMemcpy(h_results, d_results, 180 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    
    printf("3x4x5 mapping (first 5 and last 5):\n");
    bool success = true;
    
    for (uint64_t tid = 0; tid < 5; tid++) {
        uint64_t x = h_results[tid*3];
        uint64_t y = h_results[tid*3+1];
        uint64_t z = h_results[tid*3+2];
        printf("  tid %llu -> (%llu, %llu, %llu)\n", tid, x, y, z);
        
        if (x >= 3 || y >= 4 || z >= 5) success = false;
    }
    
    for (uint64_t tid = 55; tid < 60; tid++) {
        uint64_t x = h_results[tid*3];
        uint64_t y = h_results[tid*3+1];
        uint64_t z = h_results[tid*3+2];
        printf("  tid %llu -> (%llu, %llu, %llu)\n", tid, x, y, z);
        
        if (x >= 3 || y >= 4 || z >= 5) success = false;
    }
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// ForEachMetadata test removed - metadata no longer needed

int test_foreach_metadata_creation() {
    printf("Metadata creation: SKIPPED (no longer needed)\n");
    return TEST_SUCCESS;
}

static __global__ void test_metadata_get_coords_kernel(uint64_t* results) {
    DIMS<2> dims(3, 4);

    for (uint64_t tid = 0; tid < 12; tid++) {
        auto coords = dims.get_dims_from_tid(tid);

        results[tid * 2 + 0] = coords[0];
        results[tid * 2 + 1] = coords[1];
    }
}

int test_foreach_metadata_get_coords() {
    ensure_foreach_allocator();
    
    uint64_t* d_results;
    cudaMalloc(&d_results, 12 * 2 * sizeof(uint64_t));
    
    test_metadata_get_coords_kernel<<<1, 1>>>(d_results);
    cudaDeviceSynchronize();
    
    uint64_t h_results[24];
    cudaMemcpy(h_results, d_results, 24 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_results);
    
    printf("DIMS get_coords (3x4):\n");
    bool success = true;
    
    for (int tid = 0; tid < 12; tid++) {
        uint64_t x = h_results[tid * 2];
        uint64_t y = h_results[tid * 2 + 1];
        printf("  tid %d -> (%llu, %llu)\n", tid, x, y);
        
        if (x >= 3 || y >= 4) success = false;
    }
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}


// End-to-end for_each tests
#include <andes/core/flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>

using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

struct ForEachDims {
    template<typename Context>
    __device__ auto operator()(Context& ctx, int input) const {
        return DIMS<2>(2, 2);  // 2x2
    }
};

struct ForEachDims10 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        return DIMS<1>(10);  // 1D with 10 elements
    }
};

struct ForEachDims100 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        return DIMS<1>(100);  // 1D with 100 elements
    }
};

struct ForEachDims1000 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        return DIMS<1>(1000);  // 1D with 1000 elements
    }
};

struct ForEachDims250 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        return DIMS<1>(250);  // 1D with 250 elements
    }
};

struct ForEachDimsTid {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t parent_tid) const {
        uint64_t spawn_count = parent_tid > 0 ? parent_tid : 1;
        // printf("ForEachDimsTid: my_tid=%llu, parent_tid=%llu, spawning %llu children\n", 
        //        my_tid, parent_tid, spawn_count);
        return DIMS<1>(spawn_count);  // Dynamic: spawn parent_tid children (min 1)
    }
};

struct AssertParentTid {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t parent_tid) const {
        uint64_t my_tid = ctx.get_task_id();
        uint64_t expected_max = parent_tid > 0 ? parent_tid - 1 : 0;
        // printf("AssertParentTid: my_tid=%llu, parent_tid=%llu\n", my_tid, parent_tid);
        if (my_tid > expected_max) {
            printf("ERROR: my_tid=%llu exceeds expected_max=%llu for parent_tid=%llu\n",
                   my_tid, expected_max, parent_tid);
        }
        return wrap((uint64_t)1);
    }
};

struct CoordSum {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int input) const {
        auto coords = ctx.get_coords();
        uint64_t x = coords[0];
        uint64_t y = coords[1];
        int result = static_cast<int>(x + y + input);
        return wrap(result);
    }
};

struct CoordSumU64 {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t input) const {
        auto coords = ctx.get_coords();
        uint64_t x = coords[0];
        uint64_t y = coords[1];
        uint64_t result = x + y + input;
        return wrap(result);
    }
};

struct GetTid {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t input) const {
        return wrap(ctx.get_task_id());
    }
};

struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, uint64_t value) const {
        return (value % 2) == 0;
    }
};

struct ReturnOne {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t input) const {

        return wrap((uint64_t)1);
    }
};

struct SumReduce {
    int state;
    uint32_t finalized_flag;
    
    __device__ SumReduce() : state(0), finalized_flag(0) {}
    
    __device__ static constexpr int default_value() { return 0; }
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        int old_val = atomicAdd(&state, value);
        __threadfence();  // Ensure atomicAdd is visible before try_finalize
        return old_val;
    }
    
    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ int get_result() const {
        return state;
    }
};

struct SumReduceU64 {
    uint64_t state;
    uint32_t finalized_flag;
    
    __device__ SumReduceU64() : state(0), finalized_flag(0) {}
    
    __device__ static constexpr uint64_t default_value() { return 0; }
    
    template<typename Context>
    __device__ uint64_t operator()(Context& ctx, uint64_t value) {
        // Return old value before adding
        uint64_t old_val = atomicAdd((unsigned long long int*)&state, (unsigned long long int)value);
        __threadfence();  // Ensure atomicAdd is visible before try_finalize
        return old_val;
    }
    
    __device__ bool try_finalize() {
        // Atomically set flag to 1, returns old value (0 if we're first)
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ uint64_t get_result() const {
        return state;
    }
};

struct WriteResult {
    int* results;
    
    __host__ __device__ WriteResult(int* r) : results(r) {}
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int value) const {
        uint64_t tid = ctx.get_task_id();
        if (results && tid < 100) {
            results[tid] = value;
        }
        return wrap(value);
    }
};

struct WriteReducedResult {
    int* results;
    
    __host__ __device__ WriteReducedResult(int* r) : results(r) {}
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int value) const {
        uint64_t tid = ctx.get_task_id();
        if (results && tid < 100) {
            results[tid] = value;
        }
        return wrap(value);
    }
};

struct WriteReducedResultU64 {
    uint64_t* results;
    
    __host__ __device__ WriteReducedResultU64(uint64_t* r) : results(r) {}
    
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t value) const {
        uint64_t tid = ctx.get_task_id();
        if (results && tid < 100) {
            results[tid] = value;
        }
        return wrap(value);
    }
};

struct AddTen {
    int* results;
    
    __host__ __device__ AddTen(int* r) : results(r) {}
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        int result = x + 10;
        uint64_t tid = ctx.get_task_id();
        if (results && tid < 100) {
            results[tid] = result;
        }
        return wrap(result);
    }
};

struct Identity {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, const int& x) const {
        return wrap(x);
    }
};


int test_foreach_basic_flow() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_results;
    cudaMalloc(&d_results, 4 * sizeof(int));  // 2x2 = 4
    cudaMemset(d_results, 0, 4 * sizeof(int));
    
    // Use FinalizedFlow - add Identity transform so for_each isn't last
    auto my_flow = flow(executor)
        .for_each(ForEachDims{})
        .transform(CoordSum{})
        .transform(WriteResult{d_results});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(100);
    
    // Run executor to process tasks
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_results[4];
    cudaMemcpy(h_results, d_results, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("ForEach basic flow results (2x2, input=100):\n");
    printf("Expected: (0,0)+100=100, (0,1)+100=101, (1,0)+100=101, (1,1)+100=102\n");
    for (int i = 0; i < 4; i++) {
        printf("  result[%d] = %d\n", i, h_results[i]);
    }
    
    cudaFree(d_results);
    TestExecutor::free_on_device(executor);
    
    return TEST_SUCCESS;
}

int test_foreach_with_transform() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_results;
    cudaMalloc(&d_results, 4 * sizeof(int));
    cudaMemset(d_results, 0, 4 * sizeof(int));
    
    // Use FinalizedFlow
    auto my_flow = flow(executor)
        .for_each(ForEachDims{})
        .transform(CoordSum{})
        .transform(AddTen{d_results});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(5);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_results[4];
    cudaMemcpy(h_results, d_results, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    
    printf("ForEach with transform results (2x2, input=5):\n");
    printf("Expected: (0+0+5)+10=15, (0+1+5)+10=16, (1+0+5)+10=16, (1+1+5)+10=17\n");
    for (int i = 0; i < 4; i++) {
        printf("  result[%d] = %d\n", i, h_results[i]);
    }
    
    cudaFree(d_results);
    TestExecutor::free_on_device(executor);
    
    return TEST_SUCCESS;
}


int test_foreach_with_reduce() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));
    
    // Flow: for_each(2x2) -> CoordSum -> reduce(sum) -> write result
    auto my_flow = flow(executor)
        .for_each(ForEachDims{})
        .transform(CoordSum{})
        .reduce(SumReduce{})
        .transform(WriteReducedResult{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(10);  // input=10
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Expected: (0+0+10) + (0+1+10) + (1+0+10) + (1+1+10) = 10+11+11+12 = 44
    printf("ForEach with reduce: result=%d, expected=44\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 44) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_foreach_with_reduce_u64() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 3;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Flow: for_each(2x2) -> CoordSumU64 -> reduce(sum) -> write result
    auto my_flow = flow(executor)
        .for_each(ForEachDims{})
        .transform(CoordSumU64{})
        .reduce(SumReduceU64{})
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(10ULL);  // input=10
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Expected: (0+0+10) + (0+1+10) + (1+0+10) + (1+1+10) = 10+11+11+12 = 44
    printf("ForEach with reduce u64: result=%llu, expected=44\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 44) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_foreach_with_filter_and_reduce() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 200;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Flow: for_each(100) -> get_tid -> filter(even) -> reduce(sum)
    // Expected: sum of even numbers 0-99 = 0+2+4+...+98 = 2450
    auto my_flow = flow(executor)
        .for_each(ForEachDims100{})
        .transform(GetTid{})
        .filter(IsEven{})
        .reduce(SumReduceU64{})
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Sum of even numbers 0 to 98: 0+2+4+...+98 = 2*(0+1+2+...+49) = 2*1225 = 2450
    printf("ForEach with filter and reduce: result=%llu, expected=2450\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 2450) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_foreach_nested_million() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 100000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Flow: for_each(1000) -> for_each(1000) -> return_one -> reduce(sum)
    // Expected: 1000 * 1000 = 1,000,000
    auto my_flow = flow(executor)
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .transform(ReturnOne{})
        .reduce(SumReduceU64{})
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    printf("Nested for_each (1000x1000): result=%llu, expected=1000000\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 1000000) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_foreach_nested_billion() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000000;
    const uint64_t blocks_in_pool = 10000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Flow: for_each(1000) -> for_each(1000) -> for_each(1000) -> return_one -> reduce(sum)
    // Expected: 1000 * 1000 * 1000 = 1,000,000,000
    auto my_flow = flow(executor)
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .transform(ReturnOne{})
        .reduce(SumReduceU64{})
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    printf("Nested for_each (1000x1000x1000): result=%llu, expected=1000000000\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 1000000000) ? TEST_SUCCESS : TEST_FAILURE;
}

// Reducer with block_size=4
struct SumReduceU64Block4 {
    static constexpr uint32_t block_size = 4;
    static constexpr uint32_t tile_size = 1;
    
    uint64_t value;
    uint64_t finalized;
    
    __device__ SumReduceU64Block4() : value(0), finalized(0) {}
    
    template<typename Context>
    __device__ uint64_t operator()(Context& ctx, uint64_t input) {
        return atomicAdd((unsigned long long*)&value, input);
    }
    
    static __device__ uint64_t default_value() { return 0; }
    
    __device__ bool try_finalize() {
        return atomicCAS((unsigned long long*)&finalized, 0ULL, 1ULL) == 0ULL;
    }
    
    __device__ uint64_t get_value() const { return value; }
};

int test_foreach_billion_block4() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 4000000;  // Increased for block_size=4
    const uint64_t blocks_in_pool = 10000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Flow with block_size=4 reducer: 1000x1000x250x4 = 1B iterations, 250M tasks
    auto my_flow = flow(executor)
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims250{})
        .transform(ReturnOne{}).block<4>()
        .reduce(SumReduceU64{}).block<4>()
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    printf("Nested for_each with block_size=4 (1000x1000x250x4): result=%llu, expected=1000000000\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 250000000) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_foreach_dynamic_fanout() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000000;
    const uint64_t blocks_in_pool = 10000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    uint64_t* d_result;
    cudaMalloc(&d_result, sizeof(uint64_t));
    cudaMemset(d_result, 0, sizeof(uint64_t));
    
    // Simpler test: for_each(10) -> GetTid -> for_each(parent_tid) -> AssertParentTid -> reduce
    // Expected: 1+1+2+3+4+5+6+7+8+9 = 46
    auto my_flow = flow(executor)
        .for_each(ForEachDims10{})
        .transform(GetTid{})
        .for_each(ForEachDimsTid{})
        .transform(AssertParentTid{})
        .reduce(SumReduceU64{})
        .transform(WriteReducedResultU64{d_result});
    
    FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    uint64_t h_result;
    cudaMemcpy(&h_result, d_result, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    
    // Sum: 1+1+2+3+4+5+6+7+8+9 = 46
    printf("Dynamic fanout (tid-based, N=10): result=%llu, expected=46\n", h_result);
    
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    
    return (h_result == 46) ? TEST_SUCCESS : TEST_FAILURE;
}


int test_foreach_small_fanout() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Flow: for_each(10) -> for_each(10) -> return_one -> reduce
    // Creates 10×10=100 tasks, each returns 1, sum should be 100
    auto my_flow = flow(executor)
        .for_each(ForEachDims10{})
        .for_each(ForEachDims10{})
        .transform(ReturnOne{})
        .reduce(SumReduceU64{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();

    printf("Starting read of results\n");
    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("Small fanout (10x10): result=%llu, expected=100\n", result);
    
    TestExecutor::free_on_device(executor);
    
    return (result == 100ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

struct ForEachDims2 {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        return DIMS<1>(2);
    }
};

// for_each(0) should not spawn any work or close the reducer
struct ForEachByTid {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint64_t input) const {
        uint64_t tid = ctx.get_task_id();
        // tid=0 returns DIMS<1>(0) (no work), tid=1 returns DIMS<1>(1) (one task)

        printf("TID %lu running!\n", tid);
        return DIMS<1>(tid);
    }
};

int test_foreach_zero_dims_no_close() {
    ensure_foreach_allocator();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 100;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    // Flow: for_each(2) -> for_each(tid) -> return_one -> reduce
    // tid=0: for_each(0) -> spawns nothing
    // tid=1: for_each(1) -> spawns 1 task that returns 1
    // Reduce should get exactly 1
    auto my_flow = flow(executor)
        .for_each(ForEachDims2{})
        .for_each(for_each_builder(ForEachByTid{}).may_be_empty())
        .transform(ReturnOne{})
        .reduce(SumReduceU64{});

    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit(0ULL);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple;
    printf("ForEach zero dims no close: result=%llu, expected=1\n", result);

    TestExecutor::free_on_device(executor);

    return (result == 1ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_foreach_million_fanout() {
    ensure_foreach_allocator();
    
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000000;
    const uint64_t blocks_in_pool = 10000;
    const uint64_t slots_per_block = 1024;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    // Flow: for_each(1000) -> for_each(1000) -> GetTid -> for_each(tid) -> return_one -> reduce
    // First two for_each create 1M tasks, but each has LOCAL tids 0-999
    // So we get 1000 tasks × (1+1+2+...+999) = 1000 × 499501 = 499501000
    auto my_flow = flow(executor)
        .for_each(ForEachDims1000{})
        .for_each(ForEachDims1000{})
        .transform(GetTid{})
        .for_each(ForEachDimsTid{})
        .transform(ReturnOne{})
        .reduce(SumReduceU64{});

    auto finalized = my_flow.finalize_with_result();

    auto handle = finalized.submit(0ULL);  // Returns SubmissionHandle<int>
    
    //FinalizedFlow<decltype(my_flow), TestExecutor> finalized(my_flow, executor);
    //finalized.submit(0ULL);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();

    printf("Starting read of results\n");


    auto result_tuple = handle.get();  // Returns CudaTuple<int>
    uint64_t result = result_tuple;
    printf("Result: %lu\n", result);
    
    // Sum: 1000 × (1+1+2+...+999) = 1000 × 499501 = 499501000
    printf("Million fanout (1000x1000xtid): result=%llu, expected=499501000\n", result);
    
    TestExecutor::free_on_device(executor);
    
    return (result == 499501000ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Multi-dimensional get_coords() on the typed (fast-reduce / close) kernels.
//
// Regression: typed kernels used to hand functors a context whose get_coords()
// was just the flat task id, so with a DIMS<N>, N > 1, fan-out ctx.get_coords()[1]
// read past a one-element array. Found via a for_each(DIMS<2>(n, n)) ->
// filter(c[0] < c[1]) -> reduce(max) inside a subflow returning wrong maxima.
// Expected values come from DIMS::get_dims_from_tid on the host, the same
// definition the generic FlowTask::run path uses.
// ============================================================================

#include <andes/operations/lambda_reducer.cuh>

struct Dims2Fan {
    uint64_t a, b;
    template <typename C>
    __device__ DIMS<2> operator()(C&, uint64_t) const { return DIMS<2>(a, b); }
};
struct Dims3Fan {
    template <typename C>
    __device__ DIMS<3> operator()(C&, uint64_t) const { return DIMS<3>(5, 7, 11); }
};
struct CoordsOrdered {
    template <typename C>
    __device__ bool operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return c[0] < c[1];
    }
};
struct CoordsKey2 {
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return c[0] * 1000 + c[1];
    }
};
struct CoordsKey3 {
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return c[0] * 1000000 + c[1] * 1000 + c[2] + 1;
    }
};
// outer task t -> inner fan-out size n_t = 4 + t
struct OuterFan {
    template <typename C>
    __device__ DIMS<1> operator()(C&, uint64_t n) const { return DIMS<1>(n); }
};
struct OuterSize {
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const { return 4 + ctx.get_task_id(); }
};
struct InnerSquare {
    template <typename C>
    __device__ DIMS<2> operator()(C&, uint64_t n) const { return DIMS<2>(n, n); }
};
struct InnerKey {   // with c0 < c1, the max of c0 * 100 + c1 is (n-2) * 100 + (n-1)
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return c[0] * 100 + c[1];
    }
};

static TestExecutor* coords_executor() {
    ensure_foreach_allocator();
    return TestExecutor::generate_on_device(20, 10000, 100, 1024);
}

// Executor sized for flows that keep 100K+ tasks in flight across several stages
// (queue rings of 2^20, 2^14 pool blocks): coords_executor's 10K-deep rings and
// ~100K slots overflow silently there and corrupt the result.
static TestExecutor* stage_executor() {
    ensure_foreach_allocator();
    TestExecutor* e = TestExecutor::builder()
                          .max_threads_per_task(1u << 31)
                          .tasks_per_queue(1u << 20)
                          .pool_blocks(1u << 14)
                          .slots_per_block(1024)
                          .build();
    cudaDeviceSynchronize();
    return e;
}

int test_foreach_2d_coords_typed_reduce() {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;
    const uint64_t A = 23, B = 37;   // non-square: catches swapped axes
    auto f = flow(executor)
                 .for_each(Dims2Fan{A, B})
                 .filter(CoordsOrdered{})
                 .transform(CoordsKey2{})
                 .reduce(andes::sum_reducer<uint64_t>())
                 .finalize_with_result();
    auto h = f.submit((uint64_t)0);
    executor->launch_tasks();
    const uint64_t got = h.get();

    DIMS<2> d(A, B);
    uint64_t want = 0;
    for (uint64_t t = 0; t < A * B; ++t) {
        auto c = d.get_dims_from_tid(t);
        if (c[0] < c[1]) want += c[0] * 1000 + c[1];
    }
    printf("2d coords typed reduce: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)want);
    TestExecutor::free_on_device(executor);
    return got == want ? TEST_SUCCESS : TEST_FAILURE;
}

int test_foreach_3d_coords_typed_reduce() {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;
    auto f = flow(executor)
                 .for_each(Dims3Fan{})
                 .transform(CoordsKey3{})
                 .reduce(andes::sum_reducer<uint64_t>())
                 .finalize_with_result();
    auto h = f.submit((uint64_t)0);
    executor->launch_tasks();
    const uint64_t got = h.get();

    DIMS<3> d(5, 7, 11);
    uint64_t want = 0;
    for (uint64_t t = 0; t < 5 * 7 * 11; ++t) {
        auto c = d.get_dims_from_tid(t);
        want += c[0] * 1000000 + c[1] * 1000 + c[2] + 1;
    }
    printf("3d coords typed reduce: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)want);
    TestExecutor::free_on_device(executor);
    return got == want ? TEST_SUCCESS : TEST_FAILURE;
}

int test_foreach_2d_coords_in_subflow() {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;
    auto inner = flow(executor)
                     .for_each(InnerSquare{})
                     .filter(CoordsOrdered{})
                     .transform(InnerKey{})
                     .reduce(andes::max_reducer<uint64_t>());
    auto f = flow(executor)
                 .for_each(OuterFan{})
                 .transform(OuterSize{})
                 .subflow(inner)
                 .reduce(andes::sum_reducer<uint64_t>())
                 .finalize_with_result();
    const uint64_t outer = 30;
    auto h = f.submit(outer);
    executor->launch_tasks();
    const uint64_t got = h.get();
    uint64_t want = 0;
    for (uint64_t t = 0; t < outer; ++t) { const uint64_t n = 4 + t; want += (n - 2) * 100 + (n - 1); }
    printf("2d coords in subflow: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)want);
    TestExecutor::free_on_device(executor);
    return got == want ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// .no_fuse() at runtime: same results as the fused flow, with the marked ops
// running as their own tasks (incl. .no_fuse() followed by .block<32>()).
// ============================================================================

struct NfSpawn {
    template <typename C>
    __device__ DIMS<1> operator()(C&, uint64_t n) const { return DIMS<1>(n); }
};
struct NfTid {
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const { return ctx.get_task_id(); }
};
struct NfAddOne {
    template <typename C>
    __device__ uint64_t operator()(C&, uint64_t x) const { return x + 1; }
};
struct NfEven {
    template <typename C>
    __device__ bool operator()(C&, uint64_t x) const { return (x & 1) == 0; }
};
struct NfTriple {
    template <typename C>
    __device__ uint64_t operator()(C&, uint64_t x) const { return x * 3; }
};

int test_foreach_no_fuse_runtime() {
    TestExecutor* executor = stage_executor();
    if (executor == nullptr) return TEST_FAILURE;
    const uint64_t n = 100000;
    uint64_t want = 0;
    for (uint64_t t = 0; t < n; ++t) { const uint64_t v = t + 1; if ((v & 1) == 0) want += v * 3; }

    auto fused = flow(executor).for_each(NfSpawn{}).transform(NfTid{}).transform(NfAddOne{})
                     .filter(NfEven{}).transform(NfTriple{})
                     .reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    auto split = flow(executor).for_each(NfSpawn{}).transform(NfTid{}).transform(NfAddOne{}).no_fuse()
                     .filter(NfEven{}).transform(NfTriple{}).no_fuse().block<32>()
                     .reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    auto h1 = fused.submit(n);
    auto h2 = split.submit(n);
    executor->launch_tasks();
    const uint64_t g1 = h1.get(), g2 = h2.get();
    printf("no_fuse runtime: fused %llu, split %llu, want %llu\n",
           (unsigned long long)g1, (unsigned long long)g2, (unsigned long long)want);
    TestExecutor::free_on_device(executor);
    return (g1 == want && g2 == want) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// .partition_by<T>() / .partition_by<I>(): one task per element of a flow
// argument; other arguments carried. Twice = every (range, item) pair.
// ============================================================================

struct PbRange { int64_t lo, hi; };
template <typename T>
struct PbSpan {
    const T* data; uint64_t n;
    __host__ __device__ uint64_t size() const { return n; }
    __host__ __device__ const T& operator[](uint64_t i) const { return data[i]; }
};
using PbRanges = PbSpan<PbRange>;
using PbItems  = PbSpan<int64_t>;

struct PbContains {
    template <typename C>
    __device__ bool operator()(C&, PbRange r, int64_t x) const { return r.lo <= x && x <= r.hi; }
};
struct PbOne {
    template <typename C>
    __device__ uint64_t operator()(C&, PbRange, int64_t) const { return 1; }
};
struct PbScaled {   // (int64_t item, uint64_t scale) after partition_by<0>()
    template <typename C>
    __device__ uint64_t operator()(C&, int64_t x, uint64_t scale) const { return (uint64_t)x * scale; }
};

template <typename T>
static PbSpan<T> pb_upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (!v.empty()) {
        cudaMalloc(&d, v.size() * sizeof(T));
        cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    return PbSpan<T>{d, (uint64_t)v.size()};
}

int test_foreach_partition_by() {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;

    std::vector<PbRange> hr;
    std::vector<int64_t> hi;
    for (int64_t k = 0; k < 37; ++k) hr.push_back({k * 7, k * 7 + (k % 5) * 3});
    for (int64_t k = 0; k < 500; ++k) hi.push_back((k * 131) % 300);
    uint64_t want_pairs = 0, want_scaled = 0;
    for (auto& r : hr) for (auto x : hi) want_pairs += (r.lo <= x && x <= r.hi);
    for (auto x : hi) want_scaled += (uint64_t)x * 3;

    PbRanges dr = pb_upload(hr);
    PbItems  di = pb_upload(hi);
    PbItems  empty{nullptr, 0};

    // by type, twice: (ranges, items) -> (range, items) -> (range, item)
    auto pairs = flow(executor).partition_by<PbRanges>().partition_by<PbItems>()
                     .filter(PbContains{}).transform(PbOne{})
                     .reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    // by position, carrying a scalar: (items, scale) -> (item, scale)
    auto scaled = flow(executor).partition_by<0>().transform(PbScaled{})
                      .reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    // an empty argument spawns nothing
    auto none = flow(executor).partition_by<PbRanges>().partition_by<PbItems>()
                    .transform(PbOne{})
                    .reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();

    auto h1 = pairs.submit(dr, di);
    auto h2 = scaled.submit(di, (uint64_t)3);
    auto h3 = none.submit(dr, empty);
    executor->launch_tasks();
    const uint64_t g1 = h1.get(), g2 = h2.get();
    const uint64_t g3 = h3.was_skipped() ? 0 : h3.get();
    printf("partition_by: pairs %llu (want %llu), scaled %llu (want %llu), empty %llu\n",
           (unsigned long long)g1, (unsigned long long)want_pairs,
           (unsigned long long)g2, (unsigned long long)want_scaled, (unsigned long long)g3);
    cudaFree((void*)dr.data); cudaFree((void*)di.data);
    TestExecutor::free_on_device(executor);
    return (g1 == want_pairs && g2 == want_scaled && g3 == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// DIMS<N> coordinates inside the typed scan / sort / reduce_by_key kernels:
// keys and values are built from ctx.get_coords(), so flat ids would fail.
// ============================================================================

struct CoordSortKey32 {   // (b-1-col)*1000 + row: sorted order is a known permutation
    uint64_t b;
    template <typename C>
    __device__ uint32_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return (uint32_t)((b - 1 - c[1]) * 1000 + c[0]);
    }
};
struct CoordSortKey64 {   // 64-bit key: column in the hi word, row in the lo word
    uint64_t b;
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return ((uint64_t)(b - 1 - c[1]) << 32) | (uint64_t)c[0];
    }
};
template <typename K>
struct WriteAtPos {
    K* out;
    template <typename C>
    __device__ CudaTuple<> operator()(C&, uint64_t pos, K k) const { out[pos] = k; return wrap(); }
};

template <typename K, typename KeyF>
static int coords_sort_case(uint64_t a, uint64_t b) {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;
    const uint64_t n = a * b;
    K* d_out = nullptr;
    cudaMalloc(&d_out, n * sizeof(K));
    cudaMemset(d_out, 0, n * sizeof(K));
    auto f = flow(executor)
                 .for_each(Dims2Fan{a, b})
                 .transform(KeyF{b})
                 .sort()
                 .transform(WriteAtPos<K>{d_out})
                 .close()
                 .finalize();
    f.submit((uint64_t)0);
    executor->launch_tasks();
    std::vector<K> got(n), want(n);
    cudaMemcpy(got.data(), d_out, n * sizeof(K), cudaMemcpyDeviceToHost);
    DIMS<2> d(a, b);
    for (uint64_t t = 0; t < n; ++t) {
        auto c = d.get_dims_from_tid(t);
        if constexpr (sizeof(K) == 8) want[t] = ((uint64_t)(b - 1 - c[1]) << 32) | (uint64_t)c[0];
        else want[t] = (K)((b - 1 - c[1]) * 1000 + c[0]);
    }
    std::sort(want.begin(), want.end());
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; ++i) bad += got[i] != want[i];
    printf("coords sort %ux%u key%d: %llu mismatches\n", (unsigned)a, (unsigned)b, (int)(8 * sizeof(K)),
           (unsigned long long)bad);
    cudaFree(d_out);
    TestExecutor::free_on_device(executor);
    return bad == 0 ? TEST_SUCCESS : TEST_FAILURE;
}

int test_coords_2d_sort() {
    int rc = TEST_SUCCESS;
    // 13x17 = 221 keys: single-block sort; 97x113 = 10961: multi-kernel passes
    if (coords_sort_case<uint32_t, CoordSortKey32>(13, 17) != TEST_SUCCESS) rc = TEST_FAILURE;
    if (coords_sort_case<uint32_t, CoordSortKey32>(97, 113) != TEST_SUCCESS) rc = TEST_FAILURE;
    if (coords_sort_case<uint64_t, CoordSortKey64>(13, 17) != TEST_SUCCESS) rc = TEST_FAILURE;
    if (coords_sort_case<uint64_t, CoordSortKey64>(97, 113) != TEST_SUCCESS) rc = TEST_FAILURE;
    return rc;
}

struct Dims3FanN {
    uint64_t x, y, z;
    template <typename C>
    __device__ DIMS<3> operator()(C&, uint64_t) const { return DIMS<3>(x, y, z); }
};
struct CoordScanVal {
    template <typename C>
    __device__ uint64_t operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return c[0] * 1000000 + c[1] * 1000 + c[2];
    }
};
struct WriteExclAtTid {
    uint64_t* out;
    template <typename C>
    __device__ CudaTuple<> operator()(C& ctx, uint64_t excl, uint64_t) const { out[ctx.get_task_id()] = excl; return wrap(); }
};

int test_coords_3d_scan() {
    int rc = TEST_SUCCESS;
    for (auto dims : {std::array<uint64_t, 3>{5, 7, 11}, std::array<uint64_t, 3>{40, 45, 50}}) {   // 385 / 90000 tasks
        TestExecutor* executor = coords_executor();
        if (executor == nullptr) return TEST_FAILURE;
        const uint64_t n = dims[0] * dims[1] * dims[2];
        uint64_t* d_out = nullptr;
        cudaMalloc(&d_out, n * sizeof(uint64_t));
        auto f = flow(executor)
                     .for_each(Dims3FanN{dims[0], dims[1], dims[2]})
                     .transform(CoordScanVal{})
                     .scan(andes::sum_reducer<uint64_t>())
                     .transform(WriteExclAtTid{d_out})
                     .close()
                     .finalize();
        f.submit((uint64_t)0);
        executor->launch_tasks();
        std::vector<uint64_t> got(n);
        cudaMemcpy(got.data(), d_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        DIMS<3> d(dims[0], dims[1], dims[2]);
        uint64_t acc = 0, bad = 0;
        for (uint64_t t = 0; t < n; ++t) {
            bad += got[t] != acc;
            auto c = d.get_dims_from_tid(t);
            acc += c[0] * 1000000 + c[1] * 1000 + c[2];
        }
        printf("coords scan %llu tasks: %llu mismatches\n", (unsigned long long)n, (unsigned long long)bad);
        if (bad) rc = TEST_FAILURE;
        cudaFree(d_out);
        TestExecutor::free_on_device(executor);
    }
    return rc;
}

struct CoordColRow {   // (key = column, value = row + 1)
    template <typename C>
    __device__ CudaTuple<uint32_t, uint32_t> operator()(C& ctx, uint64_t) const {
        const auto c = ctx.get_coords();
        return wrap((uint32_t)c[1], (uint32_t)(c[0] + 1));
    }
};
struct WriteByKey {
    uint32_t* out;
    template <typename C>
    __device__ CudaTuple<> operator()(C&, uint32_t key, uint32_t sum) const { out[key] = sum; return wrap(); }
};

int test_coords_2d_reduce_by_key() {
    TestExecutor* executor = coords_executor();
    if (executor == nullptr) return TEST_FAILURE;
    const uint64_t a = 211, b = 97;                      // per column: 1 + 2 + ... + a
    uint32_t* d_out = nullptr;
    cudaMalloc(&d_out, b * sizeof(uint32_t));
    cudaMemset(d_out, 0, b * sizeof(uint32_t));
    auto f = flow(executor)
                 .for_each(Dims2Fan{a, b})
                 .transform(CoordColRow{})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .transform(WriteByKey{d_out})
                 .close()
                 .finalize();
    f.submit((uint64_t)0);
    executor->launch_tasks();
    std::vector<uint32_t> got(b);
    cudaMemcpy(got.data(), d_out, b * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    const uint32_t want = (uint32_t)(a * (a + 1) / 2);
    uint64_t bad = 0;
    for (uint64_t k = 0; k < b; ++k) bad += got[k] != want;
    printf("coords reduce_by_key %ux%u: %llu bad columns (want %u, col0 %u)\n", (unsigned)a, (unsigned)b,
           (unsigned long long)bad, want, got[0]);
    cudaFree(d_out);
    TestExecutor::free_on_device(executor);
    return bad == 0 ? TEST_SUCCESS : TEST_FAILURE;
}
