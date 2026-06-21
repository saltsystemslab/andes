// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the expanded set of chain shapes admitted by LastHolderIsFastReduce and
// has_close_ending (TRANSFORM + FILTER in any order before the terminal
// REDUCE or CLOSE).
//
// Each test runs at a small scale (~1k items) so the suite stays fast;
// the perf-sized exercises live in andes_benchmarks/tests/src/_typed_kernel_probe.cu.

#include "typed_kernel_chain_wrapper.h"

#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

inline void ensure_allocator_typed_kernel() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        initialized = true;
    }
}

// ============================================================================
// Functors shared across the variants.
// ============================================================================

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>((uint32_t)n); }
};

// id+1 — produces the per-task scalar value
struct InitId {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const {
        return wrap(ctx.get_task_id() + 1ULL);
    }
};

// Pure transform: v -> v (Identity-style placeholder used to grow the chain)
struct PassThrough {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { return wrap(v); }
};

// Pure transform: v -> v * 3
struct Triple {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { return wrap(v * 3ULL); }
};

// Filter: keep only even values
struct KeepEven {
    template <typename Ctx>
    __device__ bool operator()(Ctx&, uint64_t v) const { return (v & 1ULL) == 0ULL; }
};

struct SumReducer {
    using value_type = uint64_t;
    __host__ __device__ static value_type identity() { return 0ULL; }
    __device__ static value_type combine(value_type a, value_type b) { return a + b; }
    __device__ static void commit(value_type* addr, value_type value) {
        atomicAdd((unsigned long long*)addr, (unsigned long long)value);
    }
};

// ============================================================================
// Host oracles
// ============================================================================

static uint64_t oracle_sum_all(uint64_t n) {
    // sum (i+1) for i in [0, n) = n(n+1)/2
    return n * (n + 1ULL) / 2ULL;
}

static uint64_t oracle_sum_even_ids(uint64_t n) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t v = i + 1ULL;
        if ((v & 1ULL) == 0ULL) s += v;
    }
    return s;
}

static uint64_t oracle_interspersed(uint64_t n) {
    // [T, F, T, T, R] = id+1 -> keep_even -> pass -> triple -> sum
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t v = i + 1ULL;
        if ((v & 1ULL) == 0ULL) s += v * 3ULL;
    }
    return s;
}

// ============================================================================
// Variants
// ============================================================================

static constexpr uint64_t N = 4096ULL;  // small enough to keep tests quick

// [T, REDUCE]
extern "C" void test_typed_kernel_transform_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor).for_each(SpawnN{}).transform(InitId{}).reduce(SumReducer{}).finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_all(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, T, REDUCE]
extern "C" void test_typed_kernel_two_transforms_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})
        .transform(PassThrough{})
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_all(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, REDUCE] — filter sits adjacent to the reducer
extern "C" void test_typed_kernel_transform_filter_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})
        .filter(KeepEven{})
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_sum_even_ids(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, T, T, REDUCE] — filter interspersed between transforms
extern "C" void test_typed_kernel_interspersed_filter_reduce(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})        // id+1
        .filter(KeepEven{})         // keep even
        .transform(PassThrough{})   // pass
        .transform(Triple{})        // *3
        .reduce(SumReducer{})
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    uint64_t want = oracle_interspersed(N);
    *result = (got == want) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, T, CLOSE, T] — close-terminated fused group followed by a single
// continuation task. The continuation transform passes the close-forwarded
// value through; we use `.finalize_with_result()` on that continuation to
// read it host-side. close picks ANY alive task via CloseMetadata::
// try_finalize (atomicCAS race winner) — for this no-filter chain that's
// any logical_tid in [0, N), so the forwarded value lands in [1, N].
extern "C" void test_typed_kernel_transform_close(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})       // val = id + 1
        .transform(PassThrough{})  // val unchanged
        .close()
        .transform(PassThrough{})  // continuation — passthrough so we observe val
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    // Some alive task's val ∈ [1, N]. Race winner — any of these is valid.
    *result = (got >= 1ULL && got <= N) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}

// [T, F, T, CLOSE, T] — filter before close. With the typed_run_kernel
// using CloseMetadata::try_finalize() to claim winners, FILTER + CLOSE
// works on the fast path with first-surviving-task semantics matching the
// slow path. Task 0 (v=1, odd) is filtered; some surviving task (v even,
// in [2, N]) wins close-forward.
extern "C" void test_typed_kernel_filter_close(int* result) {
    ensure_allocator_typed_kernel();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);

    auto f = flow(executor)
        .for_each(SpawnN{})
        .transform(InitId{})        // val = id + 1
        .filter(KeepEven{})         // keep even v ∈ {2, 4, …, N}
        .transform(PassThrough{})
        .close()
        .transform(PassThrough{})   // continuation
        .finalize_with_result();
    auto h = f.submit(N);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    // A surviving (even) val wins close-forward — got must be positive and even.
    *result = (got >= 2ULL && got <= N && (got & 1ULL) == 0ULL) ? 1 : 0;
    TestExecutor::free_on_device(executor);
}
