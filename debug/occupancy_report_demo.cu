/**
 * @file occupancy_report_demo.cu
 * @brief Runnable demo of the ANDES_STATS occupancy / flow-structure report.
 *
 * When built with -DANDES_STATS=ON, every launch_tasks() prints, for each flow
 * submitted since the last launch:
 *   1. the flow broken into its fused task groups ("blocks of tasks"),
 *   2. which kernel each group dispatches — determined statically from the
 *      holder chain (typed_reduce_kernel / typed_run_close_blockwise /
 *      typed_run_kernel (close) / the generic process_tasks_kernel), and
 *   3. that kernel's occupancy: registers, spill, static+dynamic smem,
 *      resident blocks/SM, and achieved occupancy %.
 *
 * Build (from the repo build dir, ANDES_STATS is what turns the report on):
 *
 *   cmake .. -DANDES_STATS=ON -DCMAKE_BUILD_TYPE=Release
 *   cmake --build . --target occupancy_report_demo
 *   ./debug/occupancy_report_demo
 *
 * The demo runs three flows, each hitting a different kernel path, and:
 *   - lets the framework print its report (what you'd see in your own code),
 *   - verifies the per-group kernel classification programmatically by reading
 *     andes::FlowStatsRegistry (populated at submit, before launch),
 *   - verifies each flow's numeric result.
 * It exits 0 only if every flow produced the right answer AND the report
 * classified every group's kernel as expected.
 */

#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace andes;
using DemoExecutor = andes::Executor<andes::GpuTaskBase*>;

// ── Functors (kept at TU scope) ────────────────────────────────────────────

// for_each: spawn `n` single-thread logical tasks.
struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>((uint32_t)n); }
};

// for_each: spawn `nb` block-cooperative logical tasks.
struct SpawnBlocks {
    uint32_t nb;
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(nb); }
};

// transform: constant 1 (so a sum-reduce over n elements == n).
struct One {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t) const { return wrap(1ULL); }
};

// transform: count each element (a pure map side effect); counter must reach N.
struct CountElem {
    unsigned long long* counter;
    template <typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx&, uint64_t) const {
        atomicAdd(counter, 1ULL);
        return wrap((uint32_t)0);
    }
};

// block<256> transform: every thread of the block bumps a global counter
// (forces the block-cooperative typed close kernel).
struct BlockBump {
    unsigned long long* counter;
    template <typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx&, int) const {
        atomicAdd(counter, 1ULL);
        return wrap((uint32_t)0);
    }
};

// Fast-path sum reducer over uint64_t.
struct SumReducer {
    using value_type = uint64_t;
    __host__ __device__ static value_type identity() { return 0ULL; }
    __device__ static value_type combine(value_type a, value_type b) { return a + b; }
    __device__ static void commit(value_type* addr, value_type value) {
        atomicAdd((unsigned long long*)addr, (unsigned long long)value);
    }
};

// ── Report inspection helpers (only meaningful under ANDES_STATS) ────────────

#ifdef ANDES_STATS
// Count groups (across all flows registered since the last launch) whose
// statically-determined kernel matches `kind`.
static int count_groups_of_kind(andes::ChainKernelKind kind) {
    int n = 0;
    for (const auto& f : andes::FlowStatsRegistry::instance().flows())
        for (const auto& g : f.groups)
            if (g.kernel_kind == (int)kind) ++n;
    return n;
}
#endif

static bool expect(bool cond, const char* what) {
    printf("  [verify] %-52s : %s\n", what, cond ? "OK" : "*** FAIL ***");
    return cond;
}

// ── Scenario 1: reduce → typed_reduce_kernel ────────────────────────────────
static bool scenario_reduce(DemoExecutor* e) {
    printf("\n############################################################\n");
    printf("# Scenario 1: for_each -> transform -> reduce\n");
    printf("#   expect the transform+reduce group to run typed_reduce_kernel\n");
    printf("############################################################\n");

    const uint64_t N = 1ULL << 20;
    auto h = flow(e).for_each(SpawnN{})
                    .transform(One{})
                    .reduce(SumReducer{})
                    .finalize_with_result()
                    .submit(N);

    // The report's static classification is available right after submit.
    bool kinds_ok = true;
#ifdef ANDES_STATS
    kinds_ok &= expect(count_groups_of_kind(ChainKernelKind::TypedReduce) >= 1,
                       "a group is classified typed_reduce_kernel");
    kinds_ok &= expect(count_groups_of_kind(ChainKernelKind::TypedClose) == 0,
                       "no close kernel in a reduce flow");
#endif

    e->launch_tasks();          // <-- prints the report, then clears the registry
    cudaDeviceSynchronize();

    uint64_t got = h.get();
    bool res_ok = expect(got == N, "reduce result == N");
    printf("  reduce got=%llu expected=%llu\n", (unsigned long long)got, (unsigned long long)N);
    return res_ok && kinds_ok;
}

// ── Scenario 2: block<256> close → typed_run_close_blockwise ────────────────
static bool scenario_block_close(DemoExecutor* e) {
    printf("\n############################################################\n");
    printf("# Scenario 2: for_each -> transform(block<256>) -> close<256>\n");
    printf("#   expect the transform+close group to run typed_run_close_blockwise\n");
    printf("############################################################\n");

    const uint32_t nb = 256;
    unsigned long long* d_counter = nullptr;
    cudaMalloc(&d_counter, sizeof(unsigned long long));
    cudaMemset(d_counter, 0, sizeof(unsigned long long));
    cudaDeviceSynchronize();

    flow(e).for_each(SpawnBlocks{nb})
           .transform(op(BlockBump{d_counter}).block<256>())
           .close<256>()
           .finalize()
           .submit(0);

    bool kinds_ok = true;
#ifdef ANDES_STATS
    kinds_ok &= expect(count_groups_of_kind(ChainKernelKind::TypedClose) >= 1,
                       "a group is classified a typed close kernel");
#endif

    e->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long got = 0;
    cudaMemcpy(&got, d_counter, sizeof(got), cudaMemcpyDeviceToHost);
    const unsigned long long want = (unsigned long long)nb * 256ULL;  // 256 threads/block bump once
    bool res_ok = expect(got == want, "block-close counter == nb*256");
    printf("  counter got=%llu expected=%llu\n", got, want);

    cudaFree(d_counter);
    return res_ok && kinds_ok;
}

// ── Scenario 3: pure map → only the generic process_tasks_kernel ────────────
static bool scenario_map(DemoExecutor* e) {
    printf("\n############################################################\n");
    printf("# Scenario 3: for_each -> transform (pure map, no reduce/close)\n");
    printf("#   expect every group to run the generic process_tasks_kernel\n");
    printf("############################################################\n");

    const uint64_t N = 1ULL << 16;
    unsigned long long* d_counter = nullptr;
    cudaMalloc(&d_counter, sizeof(unsigned long long));
    cudaMemset(d_counter, 0, sizeof(unsigned long long));
    cudaDeviceSynchronize();

    flow(e).for_each(SpawnN{})
           .transform(CountElem{d_counter})
           .finalize()
           .submit(N);

    bool kinds_ok = true;
#ifdef ANDES_STATS
    kinds_ok &= expect(count_groups_of_kind(ChainKernelKind::TypedReduce) == 0 &&
                       count_groups_of_kind(ChainKernelKind::TypedClose) == 0,
                       "no typed kernels — all groups generic");
    kinds_ok &= expect(count_groups_of_kind(ChainKernelKind::Generic) >= 1,
                       "at least one generic process_tasks_kernel group");
#endif

    e->launch_tasks();
    cudaDeviceSynchronize();

    unsigned long long got = 0;
    cudaMemcpy(&got, d_counter, sizeof(got), cudaMemcpyDeviceToHost);
    bool res_ok = expect(got == N, "map ran the transform for every element");
    printf("  counter got=%llu expected=%llu\n", got, (unsigned long long)N);

    cudaFree(d_counter);
    return res_ok && kinds_ok;
}

int main() {
    printf("=== Andes occupancy / flow-structure report demo ===\n");
#ifndef ANDES_STATS
    printf("\nNOTE: built WITHOUT -DANDES_STATS. The flows will run and be\n"
           "verified, but no report is printed. Rebuild with -DANDES_STATS=ON\n"
           "to see the per-group occupancy report.\n");
#else
    printf("\nBuilt with ANDES_STATS: each launch_tasks() below prints the flow\n"
           "structure + per-group kernel occupancy. Read the 'Andes Flows'\n"
           "section for which kernel each stage runs and its occupancy.\n");
#endif

    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    DemoExecutor* e = DemoExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
    cudaDeviceSynchronize();

    bool ok = true;
    ok &= scenario_reduce(e);
    ok &= scenario_block_close(e);
    ok &= scenario_map(e);

    printf("\n=== Demo %s ===\n", ok ? "PASSED (all flows correct + kernels classified as expected)"
                                     : "FAILED");
    DemoExecutor::free_on_device(e);
    return ok ? 0 : 1;
}
