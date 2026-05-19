// Performance benchmarks for deterministic_aggregate. Separate TU from
// deterministic_aggregate_wrapper.cu so process_tasks_kernel is instantiated
// per-TU under anonymous-namespace mangling (keeps each TU under nvlink's
// per-kernel static-shared limit). Mirrors det_reduce_perf_wrapper.cu.
//
// Each benchmark prints a `PERF:` line to stderr and always returns SUCCESS
// after a quick correctness check. They are informational — only fail if
// the underlying correctness regresses.

#include "deterministic_aggregate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/concurrent_vector.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_initialized_perf() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        // Generous per-thread stack in both Debug and Release. nvlink
        // cannot bound the vtable call graph through process_tasks_kernel,
        // so the deep cascade walk + CDP launches need the larger limit
        // to avoid silent stack-overflow on Release (same fix as det_reduce
        // perf wrapper — see 0cb410b).
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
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

// ─── Perf 1: 1M-element for_each → deterministic_aggregate (Phase 1) ──────
// Scalar lambda return (each leaf returns its tid as int). Phase 1 stride-1
// fast path — no cascade, single last-writer walks slots into a CV.
// Compares against `.aggregate(...)` (the non-deterministic, hash-table-
// backed aggregate operator) on the same shape.
namespace {
constexpr uint64_t kPerfAggForEachN = 1ull << 20;  // 1,048,576

TestExecutor* make_perf_for_each_executor() {
    return TestExecutor::generate_on_device(
        /*n_queues*/ 28, /*tasks_per_queue*/ 1 << 20,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 512);
}
struct PerfAggForEachDims {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& /*ctx*/, int /*x*/) const {
        return DIMS<1>(kPerfAggForEachN);
    }
};
struct PerfAggEmitTid {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int /*x*/) const {
        return static_cast<int>(ctx.get_task_id());
    }
};
// Cheap consumer that just sums the result vector so we exercise the full
// pipeline through EXTRACT_AGGREGATE_RESULT + a follow-on transform.
struct PerfAggSumOut {
    uint64_t* out;
    template<typename Ctx, typename T>
    __device__ CudaTuple<int> operator()(Ctx& /*ctx*/, ConcurrentVector<T>* vec) const {
        uint64_t s = 0;
        const uint64_t n = vec->size();
        for (uint64_t i = 0; i < n; ++i) s += static_cast<uint64_t>((*vec)[i]);
        *out = s;
        return wrap(0);
    }
};
}  // namespace

static uint64_t perf_agg_for_each_run() {
    TestExecutor* executor = make_perf_for_each_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each(PerfAggForEachDims{})
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> int {
            return static_cast<int>(ctx.get_task_id());
        })
        .transform(PerfAggSumOut{d_sum});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_for_each_1m() {
    ensure_allocator_initialized_perf();

    // Sum 0..(N-1) = N*(N-1)/2.
    constexpr uint64_t kExpected = kPerfAggForEachN * (kPerfAggForEachN - 1ull) / 2ull;
    uint64_t det_val = perf_agg_for_each_run();
    if (det_val != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_for_each_1m] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 5;
    double det_ms = time_avg_ms(perf_agg_for_each_run, /*warmup*/ 1, kRuns);
    double det_thpt = static_cast<double>(kPerfAggForEachN) / (det_ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_for_each_1m  N=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggForEachN),
            det_ms, det_thpt);
    return TEST_SUCCESS;
}

// ─── Perf 2: D=8 binary recurse tree → deterministic_aggregate ────────────
// Phase 3b path: each tree at depth D has 2^(D+1)-1 = 511 nodes contributing
// 1 element each. With outer FOR_EACH spawning 8 trees, total = 8*511 =
// 4088 elements per run, exercising the cascade through ~D levels. The
// per-tree root-cascade concat (511 elements) is below the spawn threshold
// (1024), so the cascade runs entirely inline.
namespace {
constexpr uint64_t kPerfAggTreeOuter = 8;
constexpr uint64_t kPerfAggTreeD     = 8;
TestExecutor* make_perf_tree_executor() {
    return TestExecutor::generate_on_device(
        /*n_queues*/ 24, /*tasks_per_queue*/ 1 << 18,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 512);
}
struct PerfAggTreeInjectDepth {
    int depth;
    template<typename Ctx>
    __device__ int operator()(Ctx& /*ctx*/, int /*x*/) const { return depth; }
};
struct PerfAggTreeBinaryBody {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) {
            ctx.subtask(PerfAggTreeBinaryBody{}, depth - 1);
            ctx.subtask(PerfAggTreeBinaryBody{}, depth - 1);
        }
        return 1;  // each node contributes 1 element
    }
};
}  // namespace

static uint64_t perf_agg_tree_run() {
    TestExecutor* executor = make_perf_tree_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& /*ctx*/, int) { return DIMS<1>(kPerfAggTreeOuter); })
        .transform(PerfAggTreeInjectDepth{static_cast<int>(kPerfAggTreeD)})
        .recurse(PerfAggTreeBinaryBody{})
        .deterministic_aggregate([] __device__ (auto& /*ctx*/, int v) -> int { return v; })
        .transform(PerfAggSumOut{d_sum});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_tree_d8() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kPerTreeNodes = (1ull << (kPerfAggTreeD + 1)) - 1ull;  // 2^(D+1) - 1
    constexpr uint64_t kExpected = kPerfAggTreeOuter * kPerTreeNodes;
    uint64_t det_val = perf_agg_tree_run();
    if (det_val != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_tree_d8] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double det_ms = time_avg_ms(perf_agg_tree_run, /*warmup*/ 1, kRuns);
    double det_thpt = static_cast<double>(kExpected) / (det_ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_tree_d8  outer=%llu  D=%llu  elements=%llu (per_tree=%llu)  "
            "det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggTreeOuter),
            static_cast<unsigned long long>(kPerfAggTreeD),
            static_cast<unsigned long long>(kExpected),
            static_cast<unsigned long long>(kPerTreeNodes),
            det_ms, det_thpt);
    return TEST_SUCCESS;
}

// ─── Perf 3: large root concat (parallel-cascade path) ────────────────────
// for_each(N=1024).transform(D=12).recurse(single-subtask).det_aggregate.
// Each tree contributes D+1=13 elements; root view holds N*13 = 13312
// elements → well above AGG_INLINE_CONCAT_THRESHOLD (1024) → exercises
// the parallel AggregateConcatTask path at the root.
namespace {
constexpr uint64_t kPerfAggRootN = 1024;
constexpr uint64_t kPerfAggRootD = 12;
struct PerfAggRootDepthSingle {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) {
            ctx.subtask(PerfAggRootDepthSingle{}, depth - 1);
        }
        return depth;
    }
};
}  // namespace

static uint64_t perf_agg_root_run() {
    TestExecutor* executor = make_perf_tree_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& /*ctx*/, int) { return DIMS<1>(kPerfAggRootN); })
        .transform(PerfAggTreeInjectDepth{static_cast<int>(kPerfAggRootD)})
        .recurse(PerfAggRootDepthSingle{})
        .deterministic_aggregate([] __device__ (auto& /*ctx*/, int v) -> int { return v; })
        .transform(PerfAggSumOut{d_sum});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_large_root() {
    ensure_allocator_initialized_perf();

    // Per tree: [D, D-1, ..., 0]. Sum = D*(D+1)/2. Per-tree count = D+1.
    constexpr uint64_t kPerTreeSum   = kPerfAggRootD * (kPerfAggRootD + 1) / 2;
    constexpr uint64_t kPerTreeCount = kPerfAggRootD + 1;
    constexpr uint64_t kExpected     = kPerfAggRootN * kPerTreeSum;
    constexpr uint64_t kTotal        = kPerfAggRootN * kPerTreeCount;
    uint64_t det_val = perf_agg_root_run();
    if (det_val != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_large_root] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double det_ms = time_avg_ms(perf_agg_root_run, /*warmup*/ 1, kRuns);
    double det_thpt = static_cast<double>(kTotal) / (det_ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_large_root  N=%llu  D=%llu  total_elems=%llu  "
            "det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggRootN),
            static_cast<unsigned long long>(kPerfAggRootD),
            static_cast<unsigned long long>(kTotal),
            det_ms, det_thpt);
    return TEST_SUCCESS;
}
