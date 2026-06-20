// Phase 4 staged demo: run a REAL Flow front-end pipeline on WorkStealingExecutor.
//
// Everything verified so far drove the WS device surface with raw GpuTaskBase
// tasks. This is the first time the actual front-end (flow().for_each().transform()
// .filter().reduce(), finalize_with_result().submit().get()) runs on the WS
// backend — the definitive "is it usable" sanity check before the full 45-wrapper
// switch. It forces out the Tier-1 integration gaps (handle finalize in
// launch_tasks, the defer/future path, defer_free reclamation) in a focused
// setting.
//
// Functors at TU scope (cudafe1 anon-namespace footgun, project memory).

#include <andes/andes.cuh>                       // flow / finalized_flow / Executor
#include <andes/operations/lambda_reducer.cuh>   // sum_reducer<T>()
#include <andes/core/work_stealing_executor.cuh> // the backend under test

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace andes;

using WSExec = andes::WorkStealingExecutor<andes::GpuTaskBase*, 256>;

// for_each: spawn N children (logical tasks).
struct GenN {
    int n;
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};

// transform: map child index -> its 1-based value. The for_each iteration index
// is the CONTEXT's task id (ctx.get_task_id()), NOT the lambda's value arg (the
// seed) — matching how the real reducer tests' GetTid functor works.
struct IndexPlus1 {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, int /*seed*/) const {
        return wrap((uint64_t)ctx.get_task_id() + 1);
    }
};

// filter: keep only even values (exercises the filter/skip path on WS).
struct KeepEven {
    template <typename Ctx>
    __device__ bool operator()(Ctx&, uint64_t v) const { return (v % 2) == 0; }
};

// transform after filter: identity (keeps the chain non-trivial).
struct Ident {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { return wrap(v); }
};

static WSExec* make_ws(uint64_t cap) {
    WSExec* e = WSExec::generate_on_device(/*resident_blocks=*/0,
                                           /*ring_capacity=*/cap,
                                           /*intake_capacity=*/cap);
    cudaDeviceSynchronize();
    return e;
}

// Case 1: for_each(N) -> transform(+1) -> reduce(sum). Expect sum(1..N).
static bool case_sum(int n) {
    WSExec* exec = make_ws((uint64_t)n * 4ull + 4096ull);
    auto f = flow(exec)
        .for_each(GenN{n})
        .transform(IndexPlus1{})
        .reduce(andes::sum_reducer<uint64_t>());
    auto handle = f.finalize_with_result().submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    auto opt = handle.try_get();                 // non-throwing: device traces flush
    uint64_t expected = (uint64_t)n * (n + 1) / 2;
    uint64_t got = opt.has_value() ? (uint64_t)*opt : 0ull;
    bool ok = opt.has_value() && (got == expected);
    printf("  sum            N=%-8d -> resolved=%d got=%-14llu expected=%-14llu [%s]\n",
           n, (int)opt.has_value(), (unsigned long long)got,
           (unsigned long long)expected, ok ? "PASS" : "FAIL");
    WSExec::free_on_device(exec);
    return ok;
}

// Case 2: for_each(N) -> transform(+1) -> filter(even) -> transform(id)
//         -> reduce(sum). Expect sum of even values in [1..N] = 2+4+...
static bool case_filter_sum(int n) {
    WSExec* exec = make_ws((uint64_t)n * 4ull + 4096ull);
    auto f = flow(exec)
        .for_each(GenN{n})
        .transform(IndexPlus1{})
        .filter(KeepEven{})
        .transform(Ident{})
        .reduce(andes::sum_reducer<uint64_t>());
    auto handle = f.finalize_with_result().submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    auto opt = handle.try_get();
    // sum of evens in [1,N]: 2+4+...+2k where 2k<=N, k=floor(N/2) -> k*(k+1)
    uint64_t k = (uint64_t)n / 2;
    uint64_t expected = k * (k + 1);
    uint64_t got = opt.has_value() ? (uint64_t)*opt : 0ull;
    bool ok = opt.has_value() && (got == expected);
    printf("  filter+sum     N=%-8d -> resolved=%d got=%-14llu expected=%-14llu [%s]\n",
           n, (int)opt.has_value(), (unsigned long long)got,
           (unsigned long long)expected, ok ? "PASS" : "FAIL");
    WSExec::free_on_device(exec);
    return ok;
}

int main() {
    printf("=== ws_flow_demo: real Flow pipeline on WorkStealingExecutor ===\n");
    andes::init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();

    bool all_ok = true;
    all_ok &= case_sum(10);
    all_ok &= case_sum(1000);
    all_ok &= case_sum(100000);
    all_ok &= case_filter_sum(10);
    all_ok &= case_filter_sum(1000);
    all_ok &= case_filter_sum(100000);

    andes::free_global_allocator();
    printf("=== %s ===\n", all_ok ? "ALL PASS" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
