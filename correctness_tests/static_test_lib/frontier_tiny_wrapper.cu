// Tiny frontiers (capacity hint 10) with the DEFAULT growth settings: every
// round of a wide search outgrows its buffer, so the frontier must grow round
// after round (and pause / resume inside a round wider than the GPU), with
// exact node counts, exact rounds and zero drops.
#include "frontier_overflow_wrapper.h"
#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
using FtExecutor = Executor<GpuTaskBase*, 256>;

__device__ unsigned long long ft_nodes = 0, ft_leaves = 0, ft_bad = 0;
__device__ unsigned int ft_max_width = 0, ft_max_round = 0;
__device__ uint32_t ft_D = 0;

static FtExecutor* ft_exec() {
    static bool init = false;
    if (!init) { andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42); init = true; }
    return FtExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);
}
static void ft_reset(uint32_t d) {
    const unsigned long long z = 0; const unsigned zu = 0;
    cudaMemcpyToSymbol(ft_nodes, &z, 8); cudaMemcpyToSymbol(ft_leaves, &z, 8); cudaMemcpyToSymbol(ft_bad, &z, 8);
    cudaMemcpyToSymbol(ft_max_width, &zu, 4); cudaMemcpyToSymbol(ft_max_round, &zu, 4);
    cudaMemcpyToSymbol(ft_D, &d, 4);
    frontier_dropped(true); frontier_resumes(true);
    cudaDeviceSynchronize();
}
struct FtCap { template<typename... A> __device__ uint32_t operator()(A...) const { return 10u; } };

// k-ary tree, node of depth d must run in round D - d; leaves counted.
template<uint32_t K>
struct FtTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&ft_nodes, 1ull);
        atomicMax(&ft_max_width, ctx.frontier_width());
        atomicMax(&ft_max_round, ctx.round());
        if (ctx.round() + depth != ft_D) atomicAdd(&ft_bad, 1ull);
        if (depth == 0) atomicAdd(&ft_leaves, 1ull);
        else for (uint32_t k = 0; k < K; ++k) if (!ctx.spawn(depth - 1)) atomicAdd(&ft_bad, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
// Fan-out of 64 in one round (more than the growth factor): 1 -> 64 -> 4096 -> 262144.
struct FtBurst {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&ft_nodes, 1ull);
        atomicMax(&ft_max_width, ctx.frontier_width());
        if (ctx.round() + depth != ft_D) atomicAdd(&ft_bad, 1ull);
        if (depth == 0) atomicAdd(&ft_leaves, 1ull);
        else for (uint32_t k = 0; k < 64; ++k) if (!ctx.spawn(depth - 1)) atomicAdd(&ft_bad, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
// Grow, shrink, grow again: a wide level, then a chain section, then wide again.
struct FtAccordion {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t phase, uint32_t left) const {
        atomicAdd(&ft_nodes, 1ull);
        // phase 0: fan out 4-ary for `left` levels; phase 1: chain of `left`; phase 2: fan out again
        if (left == 0) {
            if (phase < 2) { ctx.spawn(phase + 1, phase == 0 ? 3u : 5u); }
            else atomicAdd(&ft_leaves, 1ull);
        } else if (phase == 1) {
            ctx.spawn(phase, left - 1);
        } else {
            for (uint32_t k = 0; k < 4; ++k) ctx.spawn(phase, left - 1);
        }
        ctx.kill_task();
        return wrap();
    }
};
// Leaves return 1 into a reduce.
struct FtLeafOne {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&ft_nodes, 1ull);
        if (depth == 0) { atomicAdd(&ft_leaves, 1ull); return 1ull; }
        for (uint32_t k = 0; k < 4; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return 0ull;
    }
};

static unsigned long long pw(unsigned long long b, uint32_t e) { unsigned long long r = 1; for (uint32_t i = 0; i < e; ++i) r *= b; return r; }
static unsigned long long tree_nodes(unsigned long long k, uint32_t d) { return (pw(k, d + 1) - 1) / (k - 1); }

static int ft_check(const char* name, unsigned long long nodes, unsigned long long leaves) {
    cudaDeviceSynchronize();
    unsigned long long n = 0, l = 0, bad = 0; unsigned w = 0, r = 0;
    cudaMemcpyFromSymbol(&n, ft_nodes, 8); cudaMemcpyFromSymbol(&l, ft_leaves, 8); cudaMemcpyFromSymbol(&bad, ft_bad, 8);
    cudaMemcpyFromSymbol(&w, ft_max_width, 4); cudaMemcpyFromSymbol(&r, ft_max_round, 4);
    const unsigned long long dropped = frontier_dropped(true), resumes = frontier_resumes(true);
    const cudaError_t e = cudaGetLastError();
    const bool ok = e == cudaSuccess && n == nodes && l == leaves && bad == 0 && dropped == 0;
    printf("[%s] nodes=%llu/%llu leaves=%llu/%llu bad=%llu dropped=%llu max_width=%u (cap 10) resumes=%llu %s\n",
           name, n, nodes, l, leaves, bad, dropped, w, resumes, ok ? "OK" : "FAIL");
    return ok ? FO_SUCCESS : FO_FAILURE;
}

// Binary tree depth 16: the buffer (hint 10) grows in every round from round 3
// to round 16 -- 14 growths in a row, up to 65536 entries.
int test_frontier_tiny_grow_every_round() {
    auto* ex = ft_exec(); int rc = FO_SUCCESS;
    for (int rep = 0; rep < 3; ++rep) {   // repeated launches reuse nothing stale
        ft_reset(16);
        auto f = flow(ex).frontier(FtTree<2>{}, FtCap{}).finalize();
        f.submit((uint32_t)16);
        ex->launch_tasks();
        rc |= ft_check("tiny binary d16", tree_nodes(2, 16), pw(2, 16));
    }
    FtExecutor::free_on_device(ex);
    return rc;
}
// 4-ary depth 11: rounds wider than the GPU holds at once (1M entries), so the
// round pauses and resumes inside itself, possibly several times.
int test_frontier_tiny_wide() {
    auto* ex = ft_exec();
    ft_reset(11);
    auto f = flow(ex).frontier(FtTree<4>{}, FtCap{}).finalize();
    f.submit((uint32_t)11);
    ex->launch_tasks();
    int rc = ft_check("tiny 4-ary d11", tree_nodes(4, 11), pw(4, 11));
    FtExecutor::free_on_device(ex);
    return rc;
}
// Fan-out 64 per round (16x the growth factor): each round outgrows the room
// the previous round provisioned.
int test_frontier_tiny_burst() {
    auto* ex = ft_exec();
    ft_reset(3);
    auto f = flow(ex).frontier(FtBurst{}, FtCap{}).finalize();
    f.submit((uint32_t)3);
    ex->launch_tasks();
    int rc = ft_check("tiny fan-out 64 d3", tree_nodes(64, 3), pw(64, 3));
    FtExecutor::free_on_device(ex);
    return rc;
}
// Wide, then a narrow chain, then wide again: grow, idle, grow further.
int test_frontier_tiny_accordion() {
    auto* ex = ft_exec();
    ft_reset(0);
    auto f = flow(ex).frontier(FtAccordion{}, FtCap{}).finalize();
    f.submit((uint32_t)0, (uint32_t)7);          // 4^7 = 16384 wide, each then chains 3, then fans 4^5
    ex->launch_tasks();
    // nodes: phase0 tree (4^8-1)/3, phase1: 16384 * 4 chain nodes, phase2: 16384 * (4^6-1)/3
    const unsigned long long w = pw(4, 7);
    const unsigned long long nodes = tree_nodes(4, 7) + w * 4 + w * tree_nodes(4, 5);
    int rc = ft_check("tiny accordion", nodes, w * pw(4, 5));
    FtExecutor::free_on_device(ex);
    return rc;
}
// A continuation after a tiny frontier sees every surviving entry once.
int test_frontier_tiny_reduce() {
    auto* ex = ft_exec();
    ft_reset(0);
    auto h = flow(ex).frontier(FtLeafOne{}, FtCap{}).reduce(sum_reducer<uint64_t>()).finalize_with_result().submit((uint32_t)9);
    ex->launch_tasks();
    const uint64_t v = h.get();
    int rc = ft_check("tiny -> reduce d9", tree_nodes(4, 9), pw(4, 9));
    if (v != pw(4, 9)) { printf("  sum=%llu want %llu FAIL\n", (unsigned long long)v, pw(4, 9)); rc = FO_FAILURE; }
    FtExecutor::free_on_device(ex);
    return rc;
}

struct FtBigCap { template<typename... A> __device__ uint32_t operator()(A...) const { return 1u << 17; } };

// ANDES_FRONTIER_GROW_WARN (default on): one host warning per launch in which a
// frontier outgrew its configured capacity; none when the capacity holds.
int test_frontier_tiny_grow_warning() {
    auto* ex = ft_exec(); int rc = FO_SUCCESS;
    const unsigned long long w0 = frontier_grow_warnings();
    ft_reset(16);
    { auto f = flow(ex).frontier(FtTree<2>{}, FtCap{}).finalize(); f.submit((uint32_t)16); ex->launch_tasks(); }
    const unsigned long long w1 = frontier_grow_warnings();
    ft_reset(16);
    { auto f = flow(ex).frontier(FtTree<2>{}, FtBigCap{}).finalize(); f.submit((uint32_t)16); ex->launch_tasks(); }
    const unsigned long long w2 = frontier_grow_warnings();
    printf("[grow warning] tiny capacity: %llu warning(s) (want 1); capacity 2^17: %llu (want 0)\n", w1 - w0, w2 - w1);
    if (w1 - w0 != 1 || w2 != w1) rc = FO_FAILURE;
    FtExecutor::free_on_device(ex);
    return rc;
}
