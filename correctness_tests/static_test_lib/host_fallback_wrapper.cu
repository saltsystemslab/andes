#include "host_fallback_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
using HostFallbackExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// Binary division: each task at depth > 0 splits into two children at depth-1.
// Total task count = 2^(depth+1) - 1. Each task emits 1 to the reduce.
struct HostFallbackBinaryDivide {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(HostFallbackBinaryDivide{}, depth - 1);
            ctx.subtask(HostFallbackBinaryDivide{}, depth - 1);
        }
        return wrap(depth);
    }
};

struct HostFallbackReturnOne {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        return wrap((uint64_t)1);
    }
};

struct HostFallbackSumReduce {
    uint64_t state;
    uint32_t finalized_flag;

    __device__ HostFallbackSumReduce() : state(0), finalized_flag(0) {}
    __device__ static constexpr uint64_t default_value() { return 0; }

    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t value) {
        return atomicAdd((unsigned long long*)&state, (unsigned long long)value);
    }

    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }

    __device__ uint64_t get_result() const { return state; }
};

int test_host_fallback_binary_divide() {
    // Host pool must be initialized first so cudaSetDeviceFlags(cudaDeviceMapHost)
    // fires before the CUDA context is created by the device pool init.
    andes_test_init_global_allocator_host(20ULL * 1024 * 1024 * 1024, 42);
    andes_test_init_global_allocator(1ULL * 1024 * 1024 * 1024, 42);

    const uint32_t n_queues        = 32;
    const uint64_t tasks_per_queue = 1'000'000'000ULL;
    // Intentionally undersized device pool: the binary recursion fills queue 0
    // beyond this within a few rounds, forcing the spill into the host
    // overflow queue.
    const uint64_t blocks_in_pool  = 1024ULL;
    const uint64_t slots_per_block = 1024;
    const uint32_t smem_bytes      = EXECUTOR_SMEM_SIZE_DEFAULT;

    // Host overflow queue capacity: ~256M task pointer slots (2 GB host pinned).
    // Each round spills < 2^depth pointers; this is plenty of headroom.
    const uint64_t host_overflow_blocks          = 32768ULL;
    const uint64_t host_overflow_slots_per_block = 8192ULL;

    HostFallbackExecutor* executor = HostFallbackExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block,
        smem_bytes,
        host_overflow_blocks, host_overflow_slots_per_block);
    if (executor == nullptr) {
        andes_test_free_global_allocator_host();
        andes_test_free_global_allocator();
        return TEST_FAILURE;
    }

    auto my_flow = flow(executor)
        .recurse(HostFallbackBinaryDivide{})
        .transform(HostFallbackReturnOne{})
        .reduce(HostFallbackSumReduce{});

    auto finalized = my_flow.finalize_with_result();

    // depth 25 → 2^26 - 1 = 67,108,863 total tasks.
    // Peak concurrent tasks ≈ 3×2^25 × 128 bytes ≈ 12.8 GB, which fits within
    // the combined 21 GB (1 GB device + 20 GB host) pool.
    auto handle = finalized.submit((uint64_t)25);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result_tuple = handle.get();
    uint64_t result = result_tuple.template get<0>();

    constexpr uint64_t expected = (1ULL << 26) - 1;
    printf("Host fallback binary divide: result=%llu, expected=%llu\n", result, expected);

    HostFallbackExecutor::free_on_device(executor);
    andes_test_free_global_allocator_host();
    andes_test_free_global_allocator();

    return (result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}
