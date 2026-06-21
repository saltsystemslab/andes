// Performance benchmarks for deterministic_reduce vs plain reduce. Lives in
// a separate TU from deterministic_reduce_wrapper.cu because the kernel for
// process_tasks_kernel is instantiated per-TU (anonymous namespace mangling)
// and shared memory is budgeted per kernel; splitting keeps each TU's
// kernel under nvlink's 48 KiB static-shared limit.
//
// Both benchmarks print a `PERF:` line to stderr and always return SUCCESS
// after a quick correctness check. They are informational — failures only
// fire if the underlying correctness regresses.

#include "deterministic_reduce_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static void ensure_allocator_initialized_perf() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

namespace {
template<typename Factory>
double time_avg_ms(Factory&& factory, int warmup, int runs) {
    using clock = std::chrono::high_resolution_clock;
    for (int i = 0; i < warmup; ++i) factory();
    auto t0 = clock::now();
    for (int i = 0; i < runs; ++i) factory();
    auto t1 = clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;
}
}  // namespace

// ─── Perf 1: 1M-element for_each sum ──────────────────────────────────────
namespace {
constexpr uint64_t kPerfForEachN = 1ull << 20;  // 1,048,576
TestExecutor* make_perf_for_each_executor() {
    return TestExecutor::generate_on_device(
        /*n_queues*/ 28, /*tasks_per_queue*/ 1 << 20,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 512);
}
struct PerfForEachDimsConst {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& /*ctx*/, int /*x*/) const {
        return DIMS<1>(kPerfForEachN);
    }
};
struct EmitOneU64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& /*ctx*/, int /*x*/) const {
        return wrap(static_cast<uint64_t>(1));
    }
};
}  // namespace

static uint64_t perf_for_each_det_run() {
    TestExecutor* executor = make_perf_for_each_executor();
    if (!executor) return 0;
    auto pipeline = flow(executor)
        .for_each(PerfForEachDimsConst{})
        .transform(EmitOneU64{})
        .deterministic_reduce(sum_reducer<uint64_t>());
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(executor);
    return v;
}

static uint64_t perf_for_each_plain_run() {
    TestExecutor* executor = make_perf_for_each_executor();
    if (!executor) return 0;
    auto pipeline = flow(executor)
        .for_each(PerfForEachDimsConst{})
        .transform(EmitOneU64{})
        .reduce(sum_reducer<uint64_t>());
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_reduce_perf_for_each_1m() {
    ensure_allocator_initialized_perf();

    uint64_t det_val   = perf_for_each_det_run();
    uint64_t plain_val = perf_for_each_plain_run();
    if (det_val != kPerfForEachN || plain_val != kPerfForEachN) {
        fprintf(stderr,
                "[det_reduce_perf_for_each_1m] correctness check failed: det=%llu plain=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(plain_val),
                static_cast<unsigned long long>(kPerfForEachN));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 5;
    double det_ms   = time_avg_ms(perf_for_each_det_run,   /*warmup*/ 1, kRuns);
    double plain_ms = time_avg_ms(perf_for_each_plain_run, /*warmup*/ 1, kRuns);

    double det_thpt   = static_cast<double>(kPerfForEachN) / (det_ms   * 1e3);   // M elem/s
    double plain_thpt = static_cast<double>(kPerfForEachN) / (plain_ms * 1e3);

    fprintf(stderr,
            "PERF: det_reduce_for_each_1m  N=%llu  det=%.3f ms (%.2f Melem/s)  plain=%.3f ms (%.2f Melem/s)  ratio=%.2fx\n",
            static_cast<unsigned long long>(kPerfForEachN),
            det_ms, det_thpt, plain_ms, plain_thpt, det_ms / plain_ms);
    return TEST_SUCCESS;
}

// ─── Perf 2: D=18 binary tree (262144 leaves) ─────────────────────────────
namespace {
constexpr uint64_t kPerfTreeD = 18;
TestExecutor* make_perf_tree_executor() {
    return TestExecutor::generate_on_device(
        /*n_queues*/ 24, /*tasks_per_queue*/ 1 << 18,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 256);
}
// Local copy of the tree-leaf-counter recurse functor — types in the main
// wrapper TU are in an anonymous namespace (TU-internal). Re-declaring here
// is the simplest way to share the structure without exposing it globally.
struct PerfLeafCountRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(PerfLeafCountRecurse{}, depth - 1);
            ctx.subtask(PerfLeafCountRecurse{}, depth - 1);
            return 0ull;
        }
        return 1ull;
    }
};
}  // namespace

static uint64_t perf_tree_det_run() {
    TestExecutor* executor = make_perf_tree_executor();
    if (!executor) return 0;
    auto pipeline = flow(executor)
        .recurse(PerfLeafCountRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());
    auto handle = pipeline.finalize_with_result().submit(kPerfTreeD);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(executor);
    return v;
}

static uint64_t perf_tree_plain_run() {
    TestExecutor* executor = make_perf_tree_executor();
    if (!executor) return 0;
    auto pipeline = flow(executor)
        .recurse(PerfLeafCountRecurse{})
        .reduce(sum_reducer<uint64_t>());
    auto handle = pipeline.finalize_with_result().submit(kPerfTreeD);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_reduce_perf_tree_d18() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kExpected = 1ull << kPerfTreeD;
    uint64_t det_val   = perf_tree_det_run();
    uint64_t plain_val = perf_tree_plain_run();
    if (det_val != kExpected || plain_val != kExpected) {
        fprintf(stderr,
                "[det_reduce_perf_tree_d18] correctness check failed: det=%llu plain=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(plain_val),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double det_ms   = time_avg_ms(perf_tree_det_run,   /*warmup*/ 1, kRuns);
    double plain_ms = time_avg_ms(perf_tree_plain_run, /*warmup*/ 1, kRuns);

    double det_thpt   = static_cast<double>(kExpected) / (det_ms   * 1e3);
    double plain_thpt = static_cast<double>(kExpected) / (plain_ms * 1e3);

    fprintf(stderr,
            "PERF: det_reduce_tree_d18  D=%llu leaves=%llu  det=%.3f ms (%.2f Mleaf/s)  plain=%.3f ms (%.2f Mleaf/s)  ratio=%.2fx\n",
            static_cast<unsigned long long>(kPerfTreeD),
            static_cast<unsigned long long>(kExpected),
            det_ms, det_thpt, plain_ms, plain_thpt, det_ms / plain_ms);
    return TEST_SUCCESS;
}
