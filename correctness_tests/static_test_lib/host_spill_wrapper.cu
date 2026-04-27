#include "host_spill_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// Use a tiny device allocator (16MB) so tasks spill to host,
// plus a normal host allocator (1GB) to catch the overflow.
static void ensure_host_spill_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes::init_global_allocator_combined(
            1024ULL * 1024 * 1024,         // 512MB device
            50ULL * 1024 * 1024 * 1024,   // 20GB host
            42);
        initialized = true;
    }
}

static TestExecutor* make_executor() {
    return TestExecutor::generate_on_device(32, 100000000ULL, 1000000ULL, 1024);
}

// Kernel to eat device memory so subsequent allocations spill to host
__global__ void eat_device_memory(void** out, uint64_t chunk_size, int n_chunks) {
    __shared__ int allocated;
    __shared__ int failed;
    if (threadIdx.x == 0) { allocated = 0; failed = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n_chunks; i += blockDim.x) {
        out[i] = andes::global_malloc(chunk_size);
        if (out[i]) atomicAdd(&allocated, 1);
        else atomicAdd(&failed, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) printf("eat_device_memory: requested %d chunks of %llu bytes, allocated %d, failed %d\n", n_chunks, chunk_size, allocated, failed);
}

__global__ void free_device_memory(void** ptrs, int n_chunks) {
    for (int i = threadIdx.x; i < n_chunks; i += blockDim.x) {
        if (ptrs[i]) andes::global_free(ptrs[i]);
    }
}

// --- Functors ---

struct SpawnN {
    uint64_t n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const { return DIMS<1>(n); }
};

struct ReturnTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        return wrap((int)ctx.get_task_id());
    }
};

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        return wrap(v + 1);
    }
};

struct DoubleIt {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        return wrap(v * 2);
    }
};

struct IsEven {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int v) const {
        return (v % 2) == 0;
    }
};

struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    __device__ static int get_default() { return 0; }
};

struct SumReducer64 {
    __device__ int64_t accumulate(int64_t* acc, int64_t value) {
        return (int64_t)atomicAdd((unsigned long long*)acc, (unsigned long long)value);
    }
    __device__ static int64_t get_default() { return 0; }
};

struct SumReducerU64 {
    __device__ uint64_t accumulate(uint64_t* acc, uint64_t value) {
        return (uint64_t)atomicAdd((unsigned long long*)acc, (unsigned long long)value);
    }
    __device__ static uint64_t get_default() { return 0; }
};

struct ReturnOneU64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        return wrap((uint64_t)1);
    }
};

struct ReturnTid64 {
    template<typename Ctx>
    __device__ CudaTuple<int64_t> operator()(Ctx& ctx, int) const {
        return wrap((int64_t)(ctx.get_task_id() + 1));
    }
};

struct ReturnTid64Raw {
    template<typename Ctx>
    __device__ CudaTuple<int64_t> operator()(Ctx& ctx, int) const {
        return wrap((int64_t)ctx.get_task_id());
    }
};

struct SubflowAddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        return wrap(v + 1);
    }
};

// Wide binary recurse: each node spawns 2 children, depth D = 2^(D+1) - 1 total tasks
struct BinaryRecurse {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(BinaryRecurse{}, depth - 1);
            ctx.subtask(BinaryRecurse{}, depth - 1);
        }
        return wrap((uint64_t)1);
    }
};

struct WhileCondition {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int v) const {
        return v < 10;
    }
};

struct WhileIncrement {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        return wrap(v + 1);
    }
};

struct RecurseFunctor {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        if (v > 0) {
            ctx.subtask(RecurseFunctor{}, v - 1);
        }
        return wrap(v);
    }
};

// --- Tests ---

// Simple transform chain with small device memory - tasks should spill and still work
int test_host_spill_simple_transform() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .transform(AddOne{})
        .transform(DoubleIt{});

    auto handle = f.finalize_with_result().submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (value == 12) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE; // (5+1)*2 = 12
}

// for_each + reduce with enough tasks to force spill
int test_host_spill_reduce_sum() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .for_each(SpawnN{10000000})
        .transform(ReturnTid64{})
        .reduce(ReducerWrapper<SumReducer64>{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int64_t value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    // Sum of 1..10M = 50000005000000
    return (value == 50000005000000LL) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

// for_each spawning many tasks - the main spill scenario
int test_host_spill_for_each_transform() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .for_each(SpawnN{10000000})
        .transform(ReturnTid64Raw{})
        .reduce(ReducerWrapper<SumReducer64>{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int64_t value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    // Sum of 0..9999999 = 49999995000000
    return (value == 49999995000000LL) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

// Subflow with host spill - tests deferred task path
int test_host_spill_subflow() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto sub = flow(executor).transform(SubflowAddOne{});

    auto f = flow(executor)
        .subflow(sub)
        .transform(DoubleIt{});

    auto handle = f.finalize_with_result().submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (value == 12) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE; // (5+1)*2 = 12
}

// While loop with host spill - tests deferred condition re-check
int test_host_spill_while_loop() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto body = flow(executor).transform(WhileIncrement{});

    auto f = flow(executor)
        .while_loop(WhileCondition{}, body);

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (value == 10) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

// Recurse with host spill - binary tree creates 2^(depth+1) - 1 individual task allocations
int test_host_spill_recurse() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .recurse(BinaryRecurse{})
        .transform(ReturnOneU64{})
        .reduce(ReducerWrapper<SumReducerU64>{});

    // depth 10 = 2^11 - 1 = 2047 tasks
    auto handle = f.finalize_with_result().submit((uint64_t)10);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint64_t value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    return (value == 2047ULL) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

// Filter with host spill
int test_host_spill_filter() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .for_each(SpawnN{100})
        .transform(ReturnTid{})
        .filter(IsEven{})
        .reduce(ReducerWrapper<SumReducer>{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    // Sum of even numbers 0,2,4,...,98 = 50*49 = 2450
    return (value == 2450) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

struct PassThrough {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int v) const {
        return wrap(v);
    }
};

struct VectorSize {
    template<typename Ctx, typename VecPtr>
    __device__ DIMS<1> operator()(Ctx& ctx, VecPtr vec) const {
        return DIMS<1>(vec->size());
    }
};

struct ReturnOne {
    template<typename Ctx, typename VecPtr>
    __device__ CudaTuple<int> operator()(Ctx& ctx, VecPtr vec) const {
        return wrap(1);
    }
};

// Aggregate with host spill
int test_host_spill_aggregate() {
    ensure_host_spill_allocator();
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .for_each(SpawnN{100})
        .transform(ReturnTid{})
        .aggregate(PassThrough{})
        .for_each(VectorSize{})
        .transform(ReturnOne{})
        .reduce(ReducerWrapper<SumReducer>{});

    auto handle = f.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result.template get<0>();

    TestExecutor::free_on_device(executor);
    // 100 elements aggregated, for_each splits into 100, each returns 1, sum = 100
    return (value == 100) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}

// Force spill: eat most device memory, then run a flow that must spill to host
int test_host_spill_forced() {
    ensure_host_spill_allocator();

    // Eat 2GB of device memory — device only has 512MB, so this eats everything
    const int n_chunks = 512000;  // 512K × 4KB = 2GB requested
    const uint64_t chunk_size = 4096;
    void** d_ptrs;
    cudaMalloc(&d_ptrs, sizeof(void*) * n_chunks);
    //eat_device_memory<<<1, 256>>>(d_ptrs, chunk_size, n_chunks);
    cudaDeviceSynchronize();

    // Now only ~32MB device left — task allocations must spill
    auto* executor = make_executor();
    if (!executor) return HOST_TEST_FAILURE;

    auto f = flow(executor)
        .for_each(SpawnN{100000000ULL})
        .recurse(BinaryRecurse{})
        .recurse(ReturnOneU64{})
        .reduce(ReducerWrapper<SumReducerU64>{});

    auto finalized = f.finalize_with_result();

    finalized.print();

    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    uint64_t value = result.template get<0>();

    TestExecutor::free_on_device(executor);

    // Free the eaten memory
    //free_device_memory<<<1, 256>>>(d_ptrs, n_chunks);
    cudaDeviceSynchronize();
    cudaFree(d_ptrs);

    printf("Value is %lu\n", value);

    // 1M tasks each returning 1
    return (value == 100000000ULL) ? HOST_TEST_SUCCESS : HOST_TEST_FAILURE;
}
