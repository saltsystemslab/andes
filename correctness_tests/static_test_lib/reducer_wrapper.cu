#include "reducer_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>
#include <limits>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_reducer_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int start) const {
        return DIMS<1>(10);
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int start) const {
        return wrap(ctx.get_task_id() + 1);
    }
};

struct GetTidUint32 {
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t start) const {
        return wrap((uint32_t)(ctx.get_task_id() + 1));
    }
};

struct GetTidUint64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t start) const {
        return wrap((uint64_t)(ctx.get_task_id() + 1));
    }
};

// Sum reducers (modern interface: identity + combine + commit).
struct SumReducerInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

struct SumReducerUint32 {
    __host__ __device__ static uint32_t identity() { return 0; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a + b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicAdd(acc, v); }
};

struct SumReducerUint64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

// Min reducers.
struct MinReducerInt {
    __host__ __device__ static int identity() { return INT_MAX; }
    __device__ static int combine(int a, int b) { return a < b ? a : b; }
    __device__ static void commit(int* acc, int v) { atomicMin(acc, v); }
};

struct MinReducerUint32 {
    __host__ __device__ static uint32_t identity() { return UINT32_MAX; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicMin(acc, v); }
};

// Max reducers.
struct MaxReducerInt {
    __host__ __device__ static int identity() { return INT_MIN; }
    __device__ static int combine(int a, int b) { return a > b ? a : b; }
    __device__ static void commit(int* acc, int v) { atomicMax(acc, v); }
};

struct MaxReducerUint64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a > b ? a : b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicMax((unsigned long long*)acc, (unsigned long long)v);
    }
};

int test_simple_sum_reducer() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<SumReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_min_reducer_int() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<MinReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 1);  // Min of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_max_reducer_int() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<MaxReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 10);  // Max of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_sum_reducer_uint32() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint32{})
        .reduce(ReducerWrapper<SumReducerUint32>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint32_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint32_t value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_sum_reducer_uint64() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint64{})
        .reduce(ReducerWrapper<SumReducerUint64>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_min_reducer_uint32() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint32{})
        .reduce(ReducerWrapper<MinReducerUint32>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint32_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint32_t value = result;
    
    bool success = (value == 1);  // Min of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_max_reducer_uint64() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint64{})
        .reduce(ReducerWrapper<MaxReducerUint64>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t value = result;
    
    bool success = (value == 10);  // Max of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
