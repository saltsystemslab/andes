#include "with_timer_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

// Migrated from the previous AndesSystem<TestExecutor>{...} RAII wrapper
// to the post-merge convention: the `gallatin_allocator_inst.cu` helper
// guards Gallatin init across TUs, and each test owns its TestExecutor
// explicitly. Matches every other test wrapper in this directory.
static void ensure_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        initialized = true;
    }
}

// Returns a raw int — Andes auto-wraps single-value transform results, so the
// downstream reducer sees CudaTuple<int> just like an explicit `wrap(x * 2)`.
struct DoubleIt {
    template<typename Context>
    __device__ int operator()(Context& /*ctx*/, int x) const {
        return x * 2;
    }
};

struct SumReducerInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// Smoke test: a flow with .with_timer() runs to completion and reports a
// positive elapsed time via handle.timer_ms().
int test_with_timer_basic() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .transform(DoubleIt{})
        .reduce(SumReducerInt{});

    auto handle = pipeline.finalize_with_result().with_timer().submit(5);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result = handle.get();
    float ms = handle.timer_ms();
    TestExecutor::free_on_device(executor);

    // 5 * 2 = 10; one input element so reduce sums to 10.
    if (result != 10) return TEST_FAILURE;
    // Timer must have run (non-zero) and be plausible (< 60 s).
    if (!(ms > 0.0f && ms < 60'000.0f)) return TEST_FAILURE;
    return TEST_SUCCESS;
}

// Named timer prints to stdout. We don't capture stdout here — just verify
// that passing a name still produces a valid timing and correct result.
int test_with_timer_named_prints() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(1, 1000, 1024, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .transform(DoubleIt{})
        .reduce(SumReducerInt{});

    auto handle = pipeline.finalize_with_result().with_timer("with_timer_named").submit(7);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int result = handle.get();
    float ms = handle.timer_ms();
    TestExecutor::free_on_device(executor);

    if (result != 14) return TEST_FAILURE;
    if (!(ms > 0.0f)) return TEST_FAILURE;
    return TEST_SUCCESS;
}
