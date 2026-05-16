#include "with_timer_wrapper.h"
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// Tuned for these smoke tests — the test workloads are tiny so a 512 MB pool
// plus a small queue is plenty. Pulled out so both test functions stay
// boilerplate-free.
static AndesParams make_test_params() {
    AndesParams p;
    p.gallatin_bytes   = 512ULL * 1024 * 1024;
    p.n_queues         = 1;
    p.tasks_per_queue  = 1000;
    p.blocks_in_pool   = 1024;
    p.slots_per_block  = 64;
    return p;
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
// positive elapsed time via handle.timer_ms(). Also demonstrates AndesSystem
// — RAII boot of allocator + executor; the destructor handles teardown.
int test_with_timer_basic() {
    AndesSystem<TestExecutor> sys{make_test_params()};

    auto pipeline = flow(sys.executor)
        .transform(DoubleIt{})
        .reduce(SumReducerInt{});

    auto handle = pipeline.finalize_with_result().with_timer().submit(5);
    sys.executor->launch_tasks();
    cudaDeviceSynchronize();

    int result = handle.get();
    float ms = handle.timer_ms();

    // 5 * 2 = 10; one input element so reduce sums to 10.
    if (result != 10) return TEST_FAILURE;
    // Timer must have run (non-zero) and be plausible (< 60 s).
    if (!(ms > 0.0f && ms < 60'000.0f)) return TEST_FAILURE;
    return TEST_SUCCESS;
}

// Named timer prints to stdout. We don't capture stdout here — just verify
// that passing a name still produces a valid timing and correct result.
int test_with_timer_named_prints() {
    AndesSystem<TestExecutor> sys{make_test_params()};

    auto pipeline = flow(sys.executor)
        .transform(DoubleIt{})
        .reduce(SumReducerInt{});

    auto handle = pipeline.finalize_with_result().with_timer("with_timer_named").submit(7);
    sys.executor->launch_tasks();
    cudaDeviceSynchronize();

    int result = handle.get();
    float ms = handle.timer_ms();

    if (result != 14) return TEST_FAILURE;
    if (!(ms > 0.0f)) return TEST_FAILURE;
    return TEST_SUCCESS;
}
