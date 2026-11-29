// close is a single-winner join: whatever reaches it, and however many tasks
// arrive, the stages after it run exactly once. These count the post-close
// stage's invocations on every route into a close (for_each / filter,
// frontier, recurse with and without the .saturate fold, wave, a chain of two
// closes, and a close whose arrivals come from different paths).
#include "close_join_wrapper.h"
#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
using CjExecutor = Executor<GpuTaskBase*, 256>;

__device__ unsigned long long cj_after = 0, cj_after2 = 0, cj_bad = 0, cj_nodes = 0;

static CjExecutor* cj_exec() {
    static bool init = false;
    if (!init) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        init = true;
    }
    return CjExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);
}
static void cj_reset() {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(cj_after, &z, 8); cudaMemcpyToSymbol(cj_after2, &z, 8);
    cudaMemcpyToSymbol(cj_bad, &z, 8); cudaMemcpyToSymbol(cj_nodes, &z, 8);
    cudaDeviceSynchronize();
}
static int cj_check(const char* name, unsigned long long want2 = ~0ull) {
    cudaDeviceSynchronize();
    unsigned long long a = 0, a2 = 0, bad = 0, n = 0;
    cudaMemcpyFromSymbol(&a, cj_after, 8); cudaMemcpyFromSymbol(&a2, cj_after2, 8);
    cudaMemcpyFromSymbol(&bad, cj_bad, 8); cudaMemcpyFromSymbol(&n, cj_nodes, 8);
    const bool ok = cudaGetLastError() == cudaSuccess && a == 1 && bad == 0 && (want2 == ~0ull || a2 == want2);
    printf("[%s] post-close stage ran %llu (want 1)", name, a);
    if (want2 != ~0ull) printf(", 2nd post-close stage ran %llu (want %llu)", a2, want2);
    printf(" bad=%llu nodes=%llu %s\n", bad, n, ok ? "OK" : "FAIL");
    return ok ? CJ_SUCCESS : CJ_FAILURE;
}

// Post-close stage: counts, and checks the forwarded value is a valid arrival.
template<uint64_t Lo, uint64_t Hi>
struct CjAfter {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const {
        atomicAdd(&cj_after, 1ull);
        if (v < Lo || v >= Hi) atomicAdd(&cj_bad, 1ull);
        return wrap(v);
    }
};
struct CjAfter2 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const { atomicAdd(&cj_after2, 1ull); return wrap(v); }
};

struct CjRange { template<typename Ctx> __device__ DIMS<1> operator()(Ctx&, uint64_t n) const { return DIMS<1>(n); } };
struct CjId { template<typename Ctx> __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t) const { return wrap((uint64_t)ctx.get_task_id() + 1000); } };
struct CjOdd { template<typename Ctx> __device__ bool operator()(Ctx&, uint64_t v) const { return (v & 1u) != 0; } };

// Frontier: 4-ary tree; leaves arrive at the close with their depth tag 7.
struct CjFrontierTree {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&cj_nodes, 1ull);
        if (depth > 0) { for (int k = 0; k < 4; ++k) ctx.spawn(depth - 1); ctx.kill_task(); }
        return wrap((uint64_t)7);
    }
};
struct CjCap { uint32_t c; template<typename... A> __device__ uint32_t operator()(A...) const { return c; } };

// Recurse: binary tree, every node arrives with value depth + 100.
struct CjRecTree {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&cj_nodes, 1ull);
        if (depth > 0) { ctx.subtask(CjRecTree{}, depth - 1); ctx.subtask(CjRecTree{}, depth - 1); }
        return wrap((uint64_t)depth + 100);
    }
};

// Wave: 5 waves of 64 threads, then the close.
struct CjWaveBody {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint64_t step) const {
        if (ctx.get_task_id() == 0) atomicAdd(&cj_nodes, 1ull);
        return wrap();
    }
};
struct CjWaveSel {
    __device__ uint32_t operator()(uint64_t& step) const { ++step; return step < 5 ? 64u : 0u; }
};

struct CjToVal { template<typename Ctx> __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t step) const { return wrap(step); } };
struct CjRange8 { template<typename Ctx> __device__ DIMS<1> operator()(Ctx&, uint64_t) const { return DIMS<1>(8); } };

int test_close_join_for_each() {
    auto* ex = cj_exec(); int rc = CJ_SUCCESS;
    cj_reset();
    { auto h = flow(ex).for_each(CjRange{}).transform(CjId{}).close().transform(CjAfter<1000, 1000 + 4096>{}).finalize_with_result().submit((uint64_t)4096);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("for_each -> transform -> close -> transform"); }
    cj_reset();
    { auto h = flow(ex).for_each(CjRange{}).transform(CjId{}).filter(CjOdd{}).close().transform(CjAfter<1000, 1000 + 4096>{}).finalize_with_result().submit((uint64_t)4096);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("for_each -> filter -> close -> transform"); }
    CjExecutor::free_on_device(ex);
    return rc;
}

int test_close_join_frontier() {
    auto* ex = cj_exec(); int rc = CJ_SUCCESS;
    for (uint32_t cap : {10u, 1u << 20}) {
        cj_reset();
        auto fin = flow(ex).frontier(CjFrontierTree{}, CjCap{cap}).close().transform(CjAfter<7, 8>{}).finalize_with_result();
        auto h = fin.submit((uint32_t)8);
        ex->launch_tasks(); (void)h.get();
        char nm[80]; snprintf(nm, sizeof(nm), "frontier (cap %u) -> close -> transform", cap);
        rc |= cj_check(nm);
    }
    CjExecutor::free_on_device(ex);
    return rc;
}

int test_close_join_recurse() {
    auto* ex = cj_exec(); int rc = CJ_SUCCESS;
    cj_reset();
    { auto h = flow(ex).recurse(CjRecTree{}).close().transform(CjAfter<100, 113>{}).finalize_with_result().submit((uint32_t)12);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("recurse -> close -> transform"); }
    // With the close fold: arrivals come both from spawned tasks (above the
    // saturation width) and from folded subtrees (fold_close_arrive).
    cj_reset();
    { auto h = flow(ex).recurse(CjRecTree{}).template saturate<16>().close().transform(CjAfter<100, 113>{}).finalize_with_result().submit((uint32_t)12);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("recurse.saturate<16> -> close -> transform"); }
    cj_reset();
    { auto h = flow(ex).recurse(CjRecTree{}).saturate().close().transform(CjAfter<100, 117>{}).finalize_with_result().submit((uint32_t)16);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("recurse.saturate() -> close -> transform"); }
    CjExecutor::free_on_device(ex);
    return rc;
}

int test_close_join_wave() {
    auto* ex = cj_exec();
    cj_reset();
    auto h = flow(ex).wave(CjWaveBody{}, CjWaveSel{}).transform(CjToVal{}).close().transform(CjAfter<5, 6>{}).finalize_with_result().submit((uint64_t)0);
    ex->launch_tasks(); (void)h.get();
    int rc = cj_check("wave -> transform -> close -> transform");
    CjExecutor::free_on_device(ex);
    return rc;
}

// Two closes in a row, the first fed by a frontier (many arrivals).
int test_close_join_chain() {
    auto* ex = cj_exec(); int rc = CJ_SUCCESS;
    cj_reset();
    { auto h = flow(ex).frontier(CjFrontierTree{}, CjCap{64}).close().transform(CjAfter<7, 8>{}).close().transform(CjAfter2{})
                 .finalize_with_result().submit((uint32_t)7);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("frontier -> close -> transform -> close -> transform", 1); }
    cj_reset();
    { auto h = flow(ex).for_each(CjRange{}).transform(CjId{}).close().transform(CjAfter<1000, 1000 + 512>{}).close().transform(CjAfter2{})
                 .finalize_with_result().submit((uint64_t)512);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("for_each -> close -> transform -> close -> transform", 1); }
    CjExecutor::free_on_device(ex);
    return rc;
}

// Arrivals from different paths into one close: a recurse whose nodes arrive
// from root-level tasks, from spawned children in later rounds and from
// folded subtrees, plus a for_each inside the recurse's continuation chain.
struct CjMixed {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth, uint32_t fan) const {
        atomicAdd(&cj_nodes, 1ull);
        if (depth > 0) for (uint32_t k = 0; k < fan; ++k) ctx.subtask(CjMixed{}, depth - 1, (k & 1u) ? 1u : 3u);
        if (depth % 3 == 1) ctx.kill_task();          // some levels do not arrive
        return wrap((uint64_t)depth + 100);
    }
};
int test_close_join_mixed() {
    auto* ex = cj_exec(); int rc = CJ_SUCCESS;
    cj_reset();
    { auto h = flow(ex).recurse(CjMixed{}).template saturate<64>().close().transform(CjAfter<100, 112>{}).finalize_with_result().submit((uint32_t)11, 3u);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("mixed recurse (spawned + folded + killed) -> close"); }
    cj_reset();
    { auto h = flow(ex).for_each(CjRange{}).transform(CjId{}).for_each(CjRange8{}).transform(CjId{}).close().transform(CjAfter<1000, 1008>{})
                 .finalize_with_result().submit((uint64_t)64);
      ex->launch_tasks(); (void)h.get(); rc |= cj_check("nested for_each (64 arrivals) -> close"); }
    CjExecutor::free_on_device(ex);
    return rc;
}
