// Phase 1 work-stealing payoff microbenchmark.
//
// Builds a deliberately SKEWED round: for_each spawns N sibling tasks (all in
// the same queue bucket, threads_per_task == 1), of which a sparse subset do
// ~heavy_mult x more work than the rest. A reduce forces every task to finish
// and yields a checkable result (== N). We time launch_tasks() (the whole
// drain) for a few (N, skew) configs.
//
// Build the SAME binary twice and diff the times:
//   nosteal: default (static process_tasks_kernel, grid sized to the work)
//   steal:   -DANDES_INTRA_ROUND_STEAL=ON (bounded self-scheduling grid)
//
// Expectation worth testing: the bulk-sync kernel already launches an
// oversubscribed grid, so CUDA's block scheduler load-balances skew for free —
// intra-round stealing only helps where the static grid can't rebalance.

#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <chrono>

using namespace andes;
using BenchExecutor = andes::Executor<andes::GpuTaskBase*>;

struct SpawnN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};

// Each task busy-loops an LCG. A sparse subset (idx % heavy_stride == 0) does
// heavy_mult x the iterations of the rest -> intra-round skew. Returns 1 (the
// LCG result feeds an always-false branch so the loop can't be optimized out),
// so the downstream sum reduces to N.
struct SkewedWork {
    int heavy_stride;
    uint32_t light_iters;
    uint32_t heavy_mult;
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, int idx) const {
        uint64_t iters = (heavy_stride > 0 && (idx % heavy_stride) == 0)
                             ? (uint64_t)light_iters * heavy_mult
                             : (uint64_t)light_iters;
        uint64_t acc = (uint64_t)idx + 1;
        for (uint64_t k = 0; k < iters; ++k)
            acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        return wrap((uint64_t)1 + (acc == 0xFFFFFFFFFFFFFFFFULL ? 1ULL : 0ULL));
    }
};

static double run_once(BenchExecutor* exec, int n, int heavy_stride,
                       uint32_t light_iters, uint32_t heavy_mult, uint64_t* out_result) {
    auto f = flow(exec)
        .for_each(SpawnN{n})
        .transform(SkewedWork{heavy_stride, light_iters, heavy_mult})
        .reduce(andes::sum_reducer<uint64_t>());
    auto handle = f.finalize_with_result().submit(0);

    auto t0 = std::chrono::high_resolution_clock::now();
    exec->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    *out_result = (uint64_t)handle.get();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void bench(BenchExecutor* exec, const char* label, int n, int heavy_stride,
                  uint32_t light_iters, uint32_t heavy_mult) {
    uint64_t result = 0;
    run_once(exec, n, heavy_stride, light_iters, heavy_mult, &result);  // warmup
    double best = 1e30;
    for (int i = 0; i < 3; ++i) {
        double ms = run_once(exec, n, heavy_stride, light_iters, heavy_mult, &result);
        if (ms < best) best = ms;
    }
    const char* ok = (result == (uint64_t)n) ? "ok" : "BAD";
    printf("  %-28s N=%-9d stride=%-6d light=%-6u mult=%-5u -> %8.2f ms  (sum=%llu %s)\n",
           label, n, heavy_stride, light_iters, heavy_mult, best,
           (unsigned long long)result, ok);
}

int main() {
#ifdef ANDES_INTRA_ROUND_STEAL
    printf("=== steal_skew_bench  [INTRA_ROUND_STEAL = ON] ===\n");
#else
    printf("=== steal_skew_bench  [INTRA_ROUND_STEAL = OFF (static)] ===\n");
#endif

    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    BenchExecutor* exec = BenchExecutor::generate_on_device(32, 4'000'000, 4'000'000, 1024);
    cudaDeviceSynchronize();

    // Uniform baselines (no skew): expect parity — HW already balances.
    bench(exec, "uniform-small",  200000, 0, 1000, 1);
    bench(exec, "uniform-large", 4000000, 0,  500, 1);

    // Skewed: a sparse set of much-heavier tasks. The case stealing should help.
    bench(exec, "skew-under",     200000, 997, 200,  500);  // ~79 static blocks (under-subscribed)
    bench(exec, "skew-over",     4000000, 997, 200,  500);  // ~15600 static blocks (over-subscribed)
    bench(exec, "skew-sparse",   4000000, 9973, 200, 2000); // rarer, heavier outliers

    BenchExecutor::free_on_device(exec);
    printf("done\n");
    return 0;
}
