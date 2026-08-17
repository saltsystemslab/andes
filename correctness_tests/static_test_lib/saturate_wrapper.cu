#include "saturate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_saturate() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        // Device-side recursion through process_tasks_kernel's vtable can't be
        // statically bounded; reserve generous per-thread stack (matches the
        // deterministic_reduce recurse tests this is modeled on).
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        initialized = true;
    }
}

// Binary recurse tree: each internal node spawns two children and contributes
// the reducer identity (0); each leaf contributes 1. Sum over the tree = number
// of leaves = 2^D. Kept at TU scope (not an anonymous namespace) to avoid the
// cudafe1 stub-generator issues heavy templated functors hit in anon namespaces.
struct LeafCountTreeRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            return 0ull;  // internal nodes contribute identity
        }
        return 1ull;      // leaf contributes 1
    }
};

// Depth chosen so the live frontier (2^k at level k) comfortably exceeds every
// saturation width under test (8/64/512), guaranteeing the fold path fires.
static constexpr uint64_t kDepth = 12;
static constexpr uint64_t kExpected = 1ull << kDepth;  // 4096 leaves

// Saturated variant: .saturate<W>() is chained onto the recurse holder (the
// last holder at that point), before the reduce that provides the fold reducer.
template<uint32_t W>
static int run_saturate_case(uint64_t expected) {
    ensure_allocator_saturate();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 20, /*tasks_per_queue*/ 1 << 15,
        /*blocks_in_pool*/ 2048, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .template saturate<W>()
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(kDepth);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[saturate<%u>] got %llu, expected %llu\n",
                W, (unsigned long long)value, (unsigned long long)expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_saturate_baseline() {
    ensure_allocator_saturate();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 1 << 15, 2048, 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(kDepth);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != kExpected) {
        fprintf(stderr, "[saturate baseline] got %llu, expected %llu\n",
                (unsigned long long)value, (unsigned long long)kExpected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_saturate_w8()   { return run_saturate_case<8>(kExpected); }
int test_saturate_w64()  { return run_saturate_case<64>(kExpected); }
int test_saturate_w512() { return run_saturate_case<512>(kExpected); }
