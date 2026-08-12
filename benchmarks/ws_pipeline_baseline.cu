// ws_pipeline_baseline.cu
// ---------------------------------------------------------------------------
// Phase-0 baseline for the WS-fused-pipeline initiative (branch
// feat/ws-fused-pipeline). Measures the CURRENT (stock main, bulk-sync)
// executor on the target chain shape:
//
//     for_each(F) -> for_each(F) -> for_each(F) -> transform(->1) -> reduce(sum)
//
// This is the exact shape of test_foreach_nested_billion, parameterised on a
// runtime fan-out F (so DIMS<1>(F) is a *dynamic* count -> exercises the real
// per-item spawn path, NOT the STATIC_DIMS compile-time fusion). Total leaves
// = F^3; the transform emits 1 per leaf and the reduce sums them, so the
// correct result is exactly F^3.
//
// The WS-fused pipeline must beat this. Two things to record from a run:
//   1. Wall time per fan-out (best-of-N, std::chrono) + leaves/s.
//   2. Register/occupancy of the FOR_EACH FlowTask::run + typed_reduce_kernel,
//      via a build with -DPTXAS_VERBOSE=ON (or the `release-profile` preset):
//      grep the build log for "Used N registers" on the FlowTask / reduce
//      kernels. That is the number the monomorphised WS kernel must drop below
//      128 (=> >=2 blocks/SM) to validate the register-wall thesis.
//
// NOTE (baseline fairness): stock main does NOT include the -14% add_task
// acquire-load fence relaxation (branch perf/addtask-acquire-load, 01b59d5).
// Report that separately; do not credit the WS engine for beating it.
//
// Build:  cmake .. -DANDES_BENCHMARKS=ON -DPTXAS_VERBOSE=ON [-DGPU_ARCHS=90]
//         cmake --build . --parallel $(nproc) --target ws_pipeline_baseline
// Run:    ./benchmarks/ws_pipeline_baseline            # default sweep
//         ./benchmarks/ws_pipeline_baseline 1000       # single F (billion)
// ---------------------------------------------------------------------------
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

#define CUDA_CHECK(call)                                                        \
    do { cudaError_t _e = (call);                                               \
         if (_e != cudaSuccess) {                                               \
             fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                     __LINE__, cudaGetErrorString(_e)); std::exit(1); }         \
    } while (0)

// ── functors ───────────────────────────────────────────────────────────────
// The seed payload (the fan-out F) is threaded through every for_each unchanged
// (for_each passes args through; the child's index comes from ctx, not args),
// so every level returns DIMS<1>(f) and the trailing transform still sees f.
struct FanOut {
    template <class C> __device__ DIMS<1> operator()(C&, uint64_t f) const {
        return DIMS<1>(f);
    }
};
// Weighted transform: W LCG steps of dummy compute per element (matches the
// prototype's leaf transform), then contributes exactly 1 so the reduce still
// equals F^3. W=0 reproduces the trivial "return 1" case. Lets us bound the
// speedup honestly as the transform (not dispatch) starts to dominate.
struct OneW {
    uint32_t W;
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const {
        uint64_t t = x + 1;
        for (uint32_t w = 0; w < W; w++) t = t * 6364136223846793005ULL + 1442695040888963407ULL;
        return wrap((uint64_t)1 + (t & 0ull));
    }
};
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

int main(int argc, char** argv) {
    // Default fan-out sweep; override with a single F on argv[1].
    std::vector<uint64_t> fanouts = {32, 64, 128, 256};
    if (argc > 1) { fanouts.clear(); fanouts.push_back(strtoull(argv[1], nullptr, 10)); }
    const uint32_t W = (argc > 2) ? (uint32_t)strtoul(argv[2], nullptr, 10) : 0u;  // transform weight

    uint64_t Fmax = 1;
    for (uint64_t f : fanouts) Fmax = std::max(Fmax, f);
    const uint64_t widest = Fmax * Fmax;   // peak # of tasks at the 3rd for_each level

    const int ITERS = 3;

    // scoped_runtime must outlive (and is declared before) the executor: it
    // auto-registers the executor and frees it at scope exit. Do NOT call
    // Exec::free_on_device() as well (double-free at teardown).
    andes::scoped_runtime rt(16ULL << 30);

    // Size queues + pool for the widest live level (~F^2 tasks), mirroring the
    // proven ratios from test_foreach_nested_billion (tasks_per_queue ~= widest,
    // pool ~= 10-12x widest).
    Exec* e = Exec::builder()
        .max_threads_per_task(1u << 31)
        .tasks_per_queue((uint32_t)(widest + widest / 2 + 4096))
        .pool_blocks((widest * 12) / 1024 + 256)
        .slots_per_block(1024)
        .build();
    if (e == nullptr) { fprintf(stderr, "executor build failed (sizing too large?)\n"); return 1; }

    // Build the compile-time chain ONCE; re-seed with each runtime F.
    auto fin = flow(e)
        .for_each(FanOut{})
        .for_each(FanOut{})
        .for_each(FanOut{})
        .transform(OneW{W})
        .reduce(ReducerWrapper<SumU64>{})
        .finalize_with_result();

    printf("# WS-fused-pipeline Phase-0 baseline (stock bulk-sync executor)\n");
    printf("# chain: for_each(F)->for_each(F)->for_each(F)->transform(1)->reduce(sum)\n");
    printf("%-8s %-16s %-16s %-6s %-12s %-14s\n",
           "F", "leaves(F^3)", "result", "ok", "best_ms", "Mleaves/s");

    for (uint64_t F : fanouts) {
        const uint64_t expected = F * F * F;

        // Correctness on a fresh submit (read the future handle).
        auto h = fin.submit(F);
        e->launch_tasks();
        CUDA_CHECK(cudaDeviceSynchronize());
        uint64_t got = h.get();
        bool ok = (got == expected);

        // Timing: best-of-ITERS wall-clock (result discarded).
        double best = 1e30;
        for (int i = 0; i < ITERS; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto ht = fin.submit(F);
            e->launch_tasks();
            CUDA_CHECK(cudaDeviceSynchronize());
            (void)ht;
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best = std::min(best, ms);
        }

        printf("%-8llu %-16llu %-16llu %-6s %-12.4f %-14.2f\n",
               (unsigned long long)F,
               (unsigned long long)expected,
               (unsigned long long)got,
               ok ? "PASS" : "FAIL",
               best,
               (double)expected / (best * 1e3));
        fflush(stdout);
    }

    return 0;
}
