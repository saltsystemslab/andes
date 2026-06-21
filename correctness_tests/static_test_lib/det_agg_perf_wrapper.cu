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
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static void ensure_allocator_initialized_perf() {
    static bool initialized = false;
    if (!initialized) {
        // 80 GB. Empirically: 64 GB (4096 segments) is fine but a true
        // 1024^3 billion run runs out of room (32 GB inner AggNodes +
        // queues/pool + 4 GB out_buf). 96 GB (6144 segments) breaks
        // gallatin in some way that makes even small TaskPath allocs
        // fail. 80 GB (5120 segments) is the middle ground we're trying.
        // NB (2026-05-27): at 50 GB → 0/10 Billion runs survive; at
        // 80 GB → ~50% survive after a correctness preamble. The
        // failure mode is gallatin returning nullptr from agg_node_alloc
        // and downstream code silently dereferencing it (andes_assert is
        // a no-op in Release). The hard nullptr-trap added in
        // agg_phase3.cuh / task.cuh now surfaces this as a clear panic
        // instead of an illegal-memory-access crash.
        andes_test_init_global_allocator(80ULL * 1024 * 1024 * 1024, 42);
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
    template<typename Ctx, typename V>
    __device__ CudaTuple<int> operator()(Ctx& /*ctx*/, V* vec) const {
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

// ─── Perf 1b: 24M-element for_each → deterministic_aggregate (Phase 1) ────
// 24M leaves, each one task writing one int. Stresses raw Andes per-task
// throughput at scale. Same shape as for_each_1m but ~25× larger.
namespace {
constexpr uint64_t kPerfAggForEach24M = 24ull * (1ull << 20);  // 25,165,824

TestExecutor* make_perf_for_each_24m_executor() {
    // Pool capacity must exceed 24M (one slot per leaf task in flight).
    // blocks_in_pool × slots_per_block = 32768 × 1024 = ~33.5M slots.
    // n_queues=32 → max queue holds 2^31 threads, fits Phase-3 materialize
    // tasks at any level (n_nodes × block_size).
    // smem 32 KB → enough room for AggMaterializeLevelTask's per-block
    // slot_offsets[K] (K up to ~2048 → 16 KB) plus other smem allocations.
    return TestExecutor::generate_on_device(
        /*n_queues*/ 32, /*tasks_per_queue*/ 1 << 21,
        /*blocks_in_pool*/ 32768, /*slots_per_block*/ 1024,
        /*smem_bytes*/ 32 * 1024);
}
struct PerfAggForEach24MDims {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& /*ctx*/, int /*x*/) const {
        return DIMS<1>(kPerfAggForEach24M);
    }
};
}  // namespace

static uint64_t perf_agg_for_each_24m_run() {
    TestExecutor* executor = make_perf_for_each_24m_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each(PerfAggForEach24MDims{})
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

int test_det_agg_perf_for_each_24m() {
    ensure_allocator_initialized_perf();

    // Sum 0..(N-1) = N*(N-1)/2. For N=24M this is ~3.16e14, fits in uint64.
    constexpr uint64_t kExpected = kPerfAggForEach24M * (kPerfAggForEach24M - 1ull) / 2ull;
    uint64_t det_val = perf_agg_for_each_24m_run();
    if (det_val != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_for_each_24m] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(det_val),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double det_ms = time_avg_ms(perf_agg_for_each_24m_run, /*warmup*/ 1, kRuns);
    double det_thpt = static_cast<double>(kPerfAggForEach24M) / (det_ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_for_each_24m  N=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggForEach24M),
            det_ms, det_thpt);
    return TEST_SUCCESS;
}

// ─── Perf 1c: 24M-element for_each → non-deterministic .aggregate(...) ────
// Same shape as for_each_24m but uses the standard `.aggregate(F)` operator
// (hash-table-backed, non-deterministic order). Lets us compare the
// deterministic_aggregate floor against the non-deterministic floor at
// the same task count, isolating "deterministic-order overhead" from
// "Andes per-task floor".
namespace {
struct PerfAggEmitTidTuple {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int /*x*/) const {
        return wrap(static_cast<int>(ctx.get_task_id()));
    }
};
// Read non-det aggregate's output. The CV elements are CudaTuple<int>
// because .aggregate(F) wraps the lambda return type. Unwrap with .get<0>().
struct PerfAggSumOutNonDet {
    uint64_t* out;
    template<typename Ctx, typename T>
    __device__ CudaTuple<int> operator()(Ctx& /*ctx*/, ConcurrentVector<T>* vec) const {
        uint64_t s = 0;
        const uint64_t n = vec->size();
        for (uint64_t i = 0; i < n; ++i) {
            auto& tup = (*vec)[i];
            s += static_cast<uint64_t>(tup.template get<0>());
        }
        *out = s;
        return wrap(0);
    }
};
}  // namespace

static uint64_t perf_agg_for_each_24m_nondet_run() {
    TestExecutor* executor = make_perf_for_each_24m_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each(PerfAggForEach24MDims{})
        .aggregate(PerfAggEmitTidTuple{})
        .transform(PerfAggSumOutNonDet{d_sum});
    auto finalized = pipeline.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

// ─── Perf 1d: same N via NESTED for_each (the "billion" benchmark shape) ──
// Mirrors `test_aggregate_billion`'s structure (nested for_each spawn)
// at 24M instead of 1B. Compares against the flat for_each(24M) variant
// above to measure whether Andes's per-parent batched spawn amortises
// per-task overhead when leaves are reached via depth-3 nested for_each.
namespace {
constexpr uint64_t kPerfAggForEach24M_Outer  = 1024;
constexpr uint64_t kPerfAggForEach24M_Middle = 1024;
constexpr uint64_t kPerfAggForEach24M_Inner  = 24;
// Total = 1024 * 1024 * 24 = 25,165,824 (same as flat 24M test).
struct ForEachDimsOuter   { template<typename C> __device__ auto operator()(C&, int) const { return DIMS<1>(kPerfAggForEach24M_Outer);  } };
struct ForEachDimsMiddle  { template<typename C, typename... A> __device__ auto operator()(C&, A...) const { return DIMS<1>(kPerfAggForEach24M_Middle); } };
struct ForEachDimsInner   { template<typename C, typename... A> __device__ auto operator()(C&, A...) const { return DIMS<1>(kPerfAggForEach24M_Inner);  } };
struct ReturnOneTuple {
    template<typename C, typename... A>
    __device__ CudaTuple<int> operator()(C&, A...) const { return wrap(1); }
};
// Cheap finalize: just record the vector size (mirrors the
// `test_aggregate_billion` benchmark's PrintAndReturnSize behaviour).
// No per-element iteration so we measure the pipeline, not the verifier.
struct AggSizeOnlyCV {
    uint64_t* out;
    template<typename C, typename V>
    __device__ CudaTuple<int> operator()(C&, V* vec) const {
        *out = vec->size();
        return wrap(0);
    }
};
}  // namespace

static uint64_t perf_agg_for_each_24m_nested_run() {
    TestExecutor* executor = make_perf_for_each_24m_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each(ForEachDimsOuter{})
        .for_each(ForEachDimsMiddle{})
        .for_each(ForEachDimsInner{})
        .transform(ReturnOneTuple{})
        .aggregate(PerfAggEmitTidTuple{})
        .transform(AggSizeOnlyCV{d_sum});
    auto finalized = pipeline.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

// Same nested shape, but routed through DETERMINISTIC_AGGREGATE instead of
// the non-deterministic .aggregate(...). Apples-to-apples comparison so we
// can isolate the deterministic-order overhead from the
// flat-vs-nested spawn-shape overhead.
namespace {
struct DetAggEmitConstInt {
    template<typename Ctx, typename... A>
    __device__ int operator()(Ctx& /*ctx*/, A...) const { return 1; }
};
}  // namespace

static uint64_t perf_det_agg_for_each_24m_nested_run() {
    TestExecutor* executor = make_perf_for_each_24m_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each(ForEachDimsOuter{})
        .for_each(ForEachDimsMiddle{})
        .for_each(ForEachDimsInner{})
        .deterministic_aggregate(DetAggEmitConstInt{})
        .transform(AggSizeOnlyCV{d_sum});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_sum;
    cudaFree(d_sum);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_for_each_24m_det_nested() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kN = kPerfAggForEach24M_Outer * kPerfAggForEach24M_Middle * kPerfAggForEach24M_Inner;
    uint64_t v = perf_det_agg_for_each_24m_nested_run();
    if (v != kN) {
        fprintf(stderr,
                "[det_agg_perf_for_each_24m_det_nested] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kN));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double ms = time_avg_ms(perf_det_agg_for_each_24m_nested_run, /*warmup*/ 1, kRuns);
    double thpt = static_cast<double>(kN) / (ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_for_each_24m_nested  N=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kN), ms, thpt);
    return TEST_SUCCESS;
}

int test_det_agg_perf_for_each_24m_nested() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kN = kPerfAggForEach24M_Outer * kPerfAggForEach24M_Middle * kPerfAggForEach24M_Inner;
    // Cheap verification: just check vec->size() == kN. No per-element scan
    // (which would add a single-thread O(N) loop to the timing — mirrors
    // `test_aggregate_billion`'s PrintAndReturnSize pattern).
    uint64_t v = perf_agg_for_each_24m_nested_run();
    if (v != kN) {
        fprintf(stderr,
                "[det_agg_perf_for_each_24m_nested] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kN));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double ms = time_avg_ms(perf_agg_for_each_24m_nested_run, /*warmup*/ 1, kRuns);
    double thpt = static_cast<double>(kN) / (ms * 1e3);

    fprintf(stderr,
            "PERF: nondet_agg_for_each_24m_nested  N=%llu  agg=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kN), ms, thpt);
    return TEST_SUCCESS;
}

int test_det_agg_perf_for_each_24m_nondet() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kExpected = kPerfAggForEach24M * (kPerfAggForEach24M - 1ull) / 2ull;
    uint64_t v = perf_agg_for_each_24m_nondet_run();
    if (v != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_for_each_24m_nondet] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double ms = time_avg_ms(perf_agg_for_each_24m_nondet_run, /*warmup*/ 1, kRuns);
    double thpt = static_cast<double>(kPerfAggForEach24M) / (ms * 1e3);

    fprintf(stderr,
            "PERF: nondet_agg_for_each_24m  N=%llu  agg=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggForEach24M),
            ms, thpt);
    return TEST_SUCCESS;
}

// ─── Perf 1e: 24M-element Phase 2 (LocalVector<int>* lambda return) ───────
// Each leaf emits a LocalVector with K elements. Exercises the stride-1
// gather-and-free finalize path (det_agg_is_vec == true) at scale. Total
// output = N * K elements; total per-leaf allocator traffic = N global_malloc
// at write + N global_free at finalize.
namespace {
constexpr uint32_t kPerfAggVecK = 4;
struct PerfAggEmitVec {
    template<typename Ctx, typename... A>
    __device__ auto operator()(Ctx& ctx, A...) const {
        auto* v = ctx.template get_shared_vector<int>(kPerfAggVecK);
        const int tid = static_cast<int>(ctx.get_task_id());
        for (uint32_t k = 0; k < kPerfAggVecK; ++k) {
            v->push_back(tid * static_cast<int>(kPerfAggVecK) + static_cast<int>(k));
        }
        return v;
    }
};
struct AggSizeOnlyDet {
    uint64_t* out;
    template<typename C, typename V>
    __device__ CudaTuple<int> operator()(C&, V* vec) const {
        *out = vec->size();
        return wrap(0);
    }
};
}  // namespace

static uint64_t perf_det_agg_for_each_24m_vec_run() {
    TestExecutor* executor = make_perf_for_each_24m_executor();
    if (!executor) return 0;
    uint64_t* d_size;
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    *d_size = 0;
    auto pipeline = flow(executor)
        .for_each(PerfAggForEach24MDims{})
        .deterministic_aggregate(PerfAggEmitVec{})
        .transform(AggSizeOnlyDet{d_size});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_size;
    cudaFree(d_size);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_for_each_24m_vec() {
    ensure_allocator_initialized_perf();

    constexpr uint64_t kExpected = kPerfAggForEach24M * kPerfAggVecK;
    uint64_t v = perf_det_agg_for_each_24m_vec_run();
    if (v != kExpected) {
        fprintf(stderr,
                "[det_agg_perf_for_each_24m_vec] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kExpected));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 3;
    double ms = time_avg_ms(perf_det_agg_for_each_24m_vec_run, /*warmup*/ 1, kRuns);
    double thpt = static_cast<double>(kExpected) / (ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_for_each_24m_vec  N=%llu  K=%u  total=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggForEach24M),
            (unsigned)kPerfAggVecK,
            static_cast<unsigned long long>(kExpected),
            ms, thpt);
    return TEST_SUCCESS;
}

// ─── Perf 1f: BILLION-scale Phase 3 (1024 × 1024 × 1024) ──────────────────
// Routed through deterministic_aggregate to validate the warp-per-node
// materialize + cascade at scale. Mirrors the shape of
// test_aggregate_billion (1000^3) but uses 1024^3 = 1,073,741,824 so the
// inner fanout matches the K boundary the materialize task is already
// tuned for. Inner-level storage:
//   1024 × 1024 = 1 M AggNodes × (64 B header + 1024 × 2 spc × 16 B slot)
//   ≈ 32 GB, plus a 4 GB out_buf of int. Hence the 96 GB pool above.
namespace {
// Climbing up to a billion in stages so we can spot the failure mode
// rather than just bisecting illegal-memory-access errors.
constexpr uint64_t kPerfAggBillionOuter  = 1024;
constexpr uint64_t kPerfAggBillionMiddle = 1024;
constexpr uint64_t kPerfAggBillionInner  = 1024;
constexpr uint64_t kPerfAggBillionTotal  =
    kPerfAggBillionOuter * kPerfAggBillionMiddle * kPerfAggBillionInner;
struct ForEachDimsBillionOuter   { template<typename C> __device__ auto operator()(C&, int) const { return DIMS<1>(kPerfAggBillionOuter);  } };
struct ForEachDimsBillionMiddle  { template<typename C, typename... A> __device__ auto operator()(C&, A...) const { return DIMS<1>(kPerfAggBillionMiddle); } };
struct ForEachDimsBillionInner   { template<typename C, typename... A> __device__ auto operator()(C&, A...) const { return DIMS<1>(kPerfAggBillionInner);  } };

TestExecutor* make_perf_billion_executor() {
    // For nested for_each, max queue depth per round is the per-level
    // expansion count (one task record per parent, each with N_DIMS = child
    // fanout). For 1024×1024×1024 that's 1 M tasks at the inner round —
    // 1 M / 32 queues = 32 K per queue. We slot 2 M per queue (8× headroom)
    // and use a leaner block pool than the previous billion attempt so
    // gallatin keeps room for the 32 GB of inner-level AggNodes.
    return TestExecutor::generate_on_device(
        /*n_queues*/ 32, /*tasks_per_queue*/ 1 << 21,
        /*blocks_in_pool*/ 8192, /*slots_per_block*/ 512,
        /*smem_bytes*/ 32 * 1024);
}
}  // namespace

static uint64_t perf_det_agg_billion_run() {
    TestExecutor* executor = make_perf_billion_executor();
    if (!executor) return 0;
    uint64_t* d_size;
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    *d_size = 0;
    auto pipeline = flow(executor)
        .for_each(ForEachDimsBillionOuter{})
        .for_each(ForEachDimsBillionMiddle{})
        .for_each(ForEachDimsBillionInner{})
        .deterministic_aggregate(DetAggEmitConstInt{})
        .transform(AggSizeOnlyDet{d_size});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_size;
    cudaFree(d_size);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_billion() {
    ensure_allocator_initialized_perf();

    uint64_t v = perf_det_agg_billion_run();
    if (v != kPerfAggBillionTotal) {
        fprintf(stderr,
                "[det_agg_perf_billion] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kPerfAggBillionTotal));
        return TEST_FAILURE;
    }

    // Just 1 timed run — 1 B leaves is expensive and the perf signal is
    // about feasibility, not statistical confidence.
    constexpr int kRuns = 1;
    double ms = time_avg_ms(perf_det_agg_billion_run, /*warmup*/ 0, kRuns);
    double thpt = static_cast<double>(kPerfAggBillionTotal) / (ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_billion  N=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggBillionTotal),
            ms, thpt);
    return TEST_SUCCESS;
}

// ─── Perf 1g: BILLION-scale FLAT for_each → deterministic_aggregate ──────
// Phase 1 stride-1 path at 1 B leaves: ONE FOR_EACH emits 1024^3 = 1.07 B
// child tasks, each writes one int to its slot, atomic-subs on a single
// view->pending counter (warp-coalesced — see warp_atomic.cuh). Different
// from the nested billion test above: that one was Phase 3 (cascade up a
// 3-level tree); this one is Phase 1 (flat single-view fan-in). Stresses
// view->pending contention + the single 4 GB result-buffer allocation +
// the zero-copy finalize path.
namespace {
constexpr uint64_t kPerfAggFlatBillion = 1024ULL * 1024ULL * 1024ULL;  // 1 073 741 824
struct ForEachDimsFlatBillion {
    template<typename C>
    __device__ auto operator()(C&, int) const { return DIMS<1>(kPerfAggFlatBillion); }
};
// Cheap consumer: just record vec->size() so timing is the framework only.
}  // namespace

static uint64_t perf_det_agg_flat_billion_run() {
    TestExecutor* executor = make_perf_billion_executor();
    if (!executor) return 0;
    uint64_t* d_size;
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    *d_size = 0;
    auto pipeline = flow(executor)
        .for_each(ForEachDimsFlatBillion{})
        .deterministic_aggregate(DetAggEmitConstInt{})
        .transform(AggSizeOnlyDet{d_size});
    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    uint64_t v = *d_size;
    cudaFree(d_size);
    TestExecutor::free_on_device(executor);
    return v;
}

int test_det_agg_perf_flat_billion() {
    ensure_allocator_initialized_perf();

    uint64_t v = perf_det_agg_flat_billion_run();
    if (v != kPerfAggFlatBillion) {
        fprintf(stderr,
                "[det_agg_perf_flat_billion] correctness failed: got=%llu expected=%llu\n",
                static_cast<unsigned long long>(v),
                static_cast<unsigned long long>(kPerfAggFlatBillion));
        return TEST_FAILURE;
    }

    constexpr int kRuns = 1;
    double ms = time_avg_ms(perf_det_agg_flat_billion_run, /*warmup*/ 0, kRuns);
    double thpt = static_cast<double>(kPerfAggFlatBillion) / (ms * 1e3);

    fprintf(stderr,
            "PERF: det_agg_flat_billion  N=%llu  det=%.3f ms (%.2f Melem/s)\n",
            static_cast<unsigned long long>(kPerfAggFlatBillion),
            ms, thpt);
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

// ─── Perf 3: large root concat (parallel-finalize path) ──────────────────
// for_each(N=1024).transform(D=12).recurse(single-subtask).det_aggregate.
// Each tree contributes D+1=13 elements; root view holds N*13 = 13312
// elements. Exercises the deferred-flatten cascade + parallel
// AggregateFinalizeTask (TILE=256 threads) at the root.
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

// ─── Bisection: shrink N and D independently of LargeRoot to localize
// the LargeRoot failure mode. Each variant uses the same chain as
// perf_agg_root_run (for_each(N).transform(D).recurse(single).det_agg)
// but with smaller N and/or smaller D, so we can tell whether the bug
// is depth-driven (cascade depth → many chain mergers per tree) or
// volume-driven (lots of concurrent chain mergers across trees).
//
// Useful regression coverage for the deferred-flatten cascade; the same
// (N, D) sweep that previously bisected the spawn-task race now tracks
// cascade behaviour across cascade depth and width.
namespace {
template<int N, int D>
struct PerfBisectInjectDepth {
    template<typename Ctx>
    __device__ int operator()(Ctx& /*ctx*/, int /*x*/) const { return D; }
};

template<int N, int D>
struct PerfBisectRecurseSingle {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int depth) const {
        if (depth > 0) {
            ctx.subtask(PerfBisectRecurseSingle<N, D>{}, depth - 1);
        }
        return depth;
    }
};

template<int N, int D>
static uint64_t bisect_run() {
    TestExecutor* executor = make_perf_tree_executor();
    if (!executor) return 0;
    uint64_t* d_sum;
    cudaMallocManaged(&d_sum, sizeof(uint64_t));
    *d_sum = 0;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& /*ctx*/, int) { return DIMS<1>(N); })
        .transform(PerfBisectInjectDepth<N, D>{})
        .recurse(PerfBisectRecurseSingle<N, D>{})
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

template<int N, int D>
static int bisect_check(const char* label) {
    constexpr uint64_t kPerTreeSum = static_cast<uint64_t>(D) * (D + 1) / 2;
    constexpr uint64_t kExpected   = static_cast<uint64_t>(N) * kPerTreeSum;
    constexpr uint64_t kTotal      = static_cast<uint64_t>(N) * (D + 1);
    uint64_t got = bisect_run<N, D>();
    if (got != kExpected) {
        fprintf(stderr,
                "[%s] correctness failed: got=%llu expected=%llu (N=%d, D=%d, total_elems=%llu)\n",
                label,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(kExpected),
                N, D,
                static_cast<unsigned long long>(kTotal));
        return TEST_FAILURE;
    }
    fprintf(stderr,
            "PERF: %s  N=%d  D=%d  total_elems=%llu  OK\n",
            label, N, D, static_cast<unsigned long long>(kTotal));
    return TEST_SUCCESS;
}
}  // namespace

// Same depth as LargeRoot (D=12), 1/8 of N (128). total_elems=1664, spawns.
// If THIS fails, the bug is depth-dependent (deep cascade per tree).
int test_det_agg_perf_bisect_smallN_deepD() {
    ensure_allocator_initialized_perf();
    return bisect_check<128, 12>("det_agg_bisect_smallN_deepD");
}

// LargeRoot's N (1024), 1/3 of D (4). total_elems=5120, spawns.
// If THIS fails, the bug is volume/contention dependent (many trees
// hitting the root view atomic at once).
int test_det_agg_perf_bisect_largeN_shallowD() {
    ensure_allocator_initialized_perf();
    return bisect_check<1024, 4>("det_agg_bisect_largeN_shallowD");
}

// Intermediate: LargeRoot N with 2/3 of D. total_elems=9216, spawns.
int test_det_agg_perf_bisect_largeN_midD() {
    ensure_allocator_initialized_perf();
    return bisect_check<1024, 8>("det_agg_bisect_largeN_midD");
}

// Same N as LargeRoot, D=2 — minimal depth that still spawns
// (total_elems=3072). Compares against largeN_shallowD: same shape, less
// depth still.
int test_det_agg_perf_bisect_largeN_d2() {
    ensure_allocator_initialized_perf();
    return bisect_check<1024, 2>("det_agg_bisect_largeN_d2");
}

// Bridge between largeN_midD (D=8, passes) and LargeRoot (D=12, fails).
int test_det_agg_perf_bisect_largeN_d10() {
    ensure_allocator_initialized_perf();
    return bisect_check<1024, 10>("det_agg_bisect_largeN_d10");
}
int test_det_agg_perf_bisect_largeN_d11() {
    ensure_allocator_initialized_perf();
    return bisect_check<1024, 11>("det_agg_bisect_largeN_d11");
}

// Half-N at the failing depth — does shrinking N alone fix it?
int test_det_agg_perf_bisect_n512_d12() {
    ensure_allocator_initialized_perf();
    return bisect_check<512, 12>("det_agg_bisect_n512_d12");
}

// Determinism check: run LargeRoot's exact shape 5 times back-to-back and
// report the sum each time. If results vary, it's a non-deterministic race.
int test_det_agg_perf_bisect_repeat_largeroot() {
    ensure_allocator_initialized_perf();
    constexpr uint64_t kExpected = 1024ull * (12ull * 13ull / 2ull);  // 79872
    bool any_fail = false;
    for (int i = 0; i < 5; ++i) {
        uint64_t got = bisect_run<1024, 12>();
        fprintf(stderr,
                "PERF: det_agg_bisect_repeat_largeroot  run=%d  got=%llu  expected=%llu  %s\n",
                i,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(kExpected),
                got == kExpected ? "OK" : "MISMATCH");
        if (got != kExpected) any_fail = true;
    }
    return any_fail ? TEST_FAILURE : TEST_SUCCESS;
}
