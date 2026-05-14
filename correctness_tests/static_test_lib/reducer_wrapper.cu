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

// Sum reducers
struct SumReducerInt {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static int get_default() {
        return 0;
    }
};

struct SumReducerUint32 {
    __device__ uint32_t accumulate(uint32_t* acc, uint32_t value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static uint32_t get_default() {
        return 0;
    }
};

struct SumReducerUint64 {
    __device__ uint64_t accumulate(uint64_t* acc, uint64_t value) {
        return (uint64_t)atomicAdd((unsigned long long*)acc, (unsigned long long)value);
    }
    
    __device__ static uint64_t get_default() {
        return 0;
    }
};

// Min reducers
struct MinReducerInt {
    __device__ int accumulate(int* acc, int value) {
        return atomicMin(acc, value);
    }
    
    __device__ static int get_default() {
        return INT_MAX;
    }
};

struct MinReducerUint32 {
    __device__ uint32_t accumulate(uint32_t* acc, uint32_t value) {
        return atomicMin(acc, value);
    }
    
    __device__ static uint32_t get_default() {
        return UINT32_MAX;
    }
};

// Max reducers
struct MaxReducerInt {
    __device__ int accumulate(int* acc, int value) {
        return atomicMax(acc, value);
    }
    
    __device__ static int get_default() {
        return INT_MIN;
    }
};

struct MaxReducerUint64 {
    __device__ uint64_t accumulate(uint64_t* acc, uint64_t value) {
        return (uint64_t)atomicMax((unsigned long long*)acc, (unsigned long long)value);
    }
    
    __device__ static uint64_t get_default() {
        return 0;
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
    int value = result.template get<0>();
    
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
    int value = result.template get<0>();
    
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
    int value = result.template get<0>();
    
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
    uint32_t value = result.template get<0>();
    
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
    uint64_t value = result.template get<0>();
    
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
    uint32_t value = result.template get<0>();
    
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
    uint64_t value = result.template get<0>();
    
    bool success = (value == 10);  // Max of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}
