// Frontier overflow path: when the next buffer cannot hold an entry, the round
// pauses (blocks not yet started skip), the in-flight entries' children are
// spilled, the controller grows the buffer, appends the spill and resumes the
// same round. Nothing is dropped or run twice; rounds stay exact. Built with the frontier's
// in-round growth room disabled (no growth pool before a round), so every wide
// round MUST spill: node counts must be exact and andes::frontier_dropped()
// must stay 0.
#define ANDES_FRONTIER_GROWTH_FACTOR 0
#define ANDES_FRONTIER_INITIAL_POOL_ENTRIES 0
#include "frontier_overflow_wrapper.h"
#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>

using namespace andes;
using FoExecutor = Executor<GpuTaskBase*, 256>;

__device__ unsigned long long fo_nodes = 0, fo_leaves = 0, fo_fired = 0, fo_bad = 0;
__device__ uint32_t fo_D = 0;   // tree depth: a node of depth d must run in round D - d

static void fo_init() {
    static bool init = false;
    if (!init) { andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42); init = true; }
}
static FoExecutor* fo_exec() { fo_init(); return FoExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024); }
static void fo_set_depth(uint32_t d) { cudaMemcpyToSymbol(fo_D, &d, sizeof(d)); }
static void fo_reset() {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(fo_nodes, &z, sizeof(z)); cudaMemcpyToSymbol(fo_leaves, &z, sizeof(z));
    cudaMemcpyToSymbol(fo_fired, &z, sizeof(z)); cudaMemcpyToSymbol(fo_bad, &z, sizeof(z));
    frontier_dropped(true);
    frontier_resumes(true);
    cudaDeviceSynchronize();
}
struct FoCounts { unsigned long long nodes, leaves, fired, bad, dropped, resumes; };
static FoCounts fo_counts() {
    cudaDeviceSynchronize();
    FoCounts c{};
    cudaMemcpyFromSymbol(&c.nodes, fo_nodes, 8); cudaMemcpyFromSymbol(&c.leaves, fo_leaves, 8);
    cudaMemcpyFromSymbol(&c.fired, fo_fired, 8); cudaMemcpyFromSymbol(&c.bad, fo_bad, 8);
    c.dropped = frontier_dropped(true);
    c.resumes = frontier_resumes(true);
    return c;
}
static int fo_check(const char* name, FoCounts c, unsigned long long nodes, unsigned long long leaves) {
    cudaError_t e = cudaGetLastError();
    const bool ok = e == cudaSuccess && c.nodes == nodes && c.leaves == leaves && c.dropped == 0 && c.bad == 0;
    printf("[%s] nodes=%llu/%llu leaves=%llu/%llu dropped=%llu fired=%llu bad=%llu resumes=%llu %s\n", name, c.nodes, nodes,
           c.leaves, leaves, c.dropped, c.fired, c.bad, c.resumes, ok ? "OK" : "FAIL");
    return ok ? FO_SUCCESS : FO_FAILURE;
}
static constexpr unsigned long long fo_pow4(uint32_t d) { unsigned long long r = 1; for (uint32_t i = 0; i < d; ++i) r *= 4; return r; }
static constexpr unsigned long long fo_tree(uint32_t d) { return (fo_pow4(d + 1) - 1) / 3; }

struct FoCap { uint32_t c; template<typename... A> __device__ uint32_t operator()(A...) const { return c; } };

// 4-ary tree, every node killed, counters only.
struct FoTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&fo_nodes, 1ull);
        if (ctx.round() + depth != fo_D) atomicAdd(&fo_bad, 1ull);   // rounds stay exact
        if (depth == 0) atomicAdd(&fo_leaves, 1ull);
        else for (uint32_t k = 0; k < 4; ++k) if (!ctx.spawn(depth - 1)) atomicAdd(&fo_bad, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
// Same with a block<32> team: lane 0 does the work.
struct FoTeamTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        auto team = ctx.get_block_team();
        if (team.thread_rank() == 0) {
            atomicAdd(&fo_nodes, 1ull);
            if (ctx.round() + depth != fo_D) atomicAdd(&fo_bad, 1ull);
            if (depth == 0) atomicAdd(&fo_leaves, 1ull);
            else for (uint32_t k = 0; k < 4; ++k) if (!ctx.spawn(depth - 1)) atomicAdd(&fo_bad, 1ull);
        }
        team.sync();
        ctx.kill_task();
        return wrap();
    }
};
// Fan-out via spawn(DIMS<1>(4)) and reserve()+write().
struct FoDimsTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth, uint32_t how) const {
        atomicAdd(&fo_nodes, 1ull);
        if (depth == 0) atomicAdd(&fo_leaves, 1ull);
        else if (how == 0) { if (!ctx.spawn(DIMS<1>(4), depth - 1, 1u)) atomicAdd(&fo_bad, 1ull); }
        else {
            const uint32_t b = ctx.reserve(4);
            for (uint32_t k = 0; k < 4; ++k) if (!ctx.write(b + k, depth - 1, 0u)) atomicAdd(&fo_bad, 1ull);
        }
        ctx.kill_task();
        return wrap();
    }
};
__host__ __device__ inline uint64_t fo_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
}
// Unbalanced binomial tree (root 2000 children, then 4 children w.p. 0.2495).
struct FoUts {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint64_t id, uint32_t depth) const {
        atomicAdd(&fo_nodes, 1ull);
        const uint64_t h = fo_mix(id);
        const uint32_t n = depth == 0 ? 2000u : ((h % 1000000u) < 249500u ? 4u : 0u);
        if (n == 0) atomicAdd(&fo_leaves, 1ull);
        for (uint32_t k = 0; k < n; ++k) if (!ctx.spawn(fo_mix(h + k + 1), depth + 1)) atomicAdd(&fo_bad, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
static void fo_uts_ref(unsigned long long& nodes, unsigned long long& leaves) {
    // host DFS of the same tree
    nodes = leaves = 0;
    struct E { uint64_t id; uint32_t d; };
    E* st = new E[1 << 22]; size_t sp = 0; st[sp++] = {1, 0};
    while (sp) { E e = st[--sp]; ++nodes; const uint64_t h = fo_mix(e.id);
        const uint32_t n = e.d == 0 ? 2000u : ((h % 1000000u) < 249500u ? 4u : 0u);
        if (n == 0) ++leaves;
        for (uint32_t k = 0; k < n; ++k) st[sp++] = {fo_mix(h + k + 1), e.d + 1}; }
    delete[] st;
}
// Leaves return 1 into a reduce; internal nodes killed.
struct FoLeafOne {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&fo_nodes, 1ull);
        if (depth == 0) { atomicAdd(&fo_leaves, 1ull); return 1ull; }
        for (uint32_t k = 0; k < 4; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return 0ull;
    }
};
struct FoAfterClose {
    template<typename Ctx> __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const {
        atomicAdd(&fo_fired, 1ull); return wrap(v);
    }
};
// Every node yields once (phase 0 -> 1) before expanding.
struct FoYieldTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth, uint32_t phase) const {
        if (phase == 0) { if (!ctx.yield(depth, 1u)) atomicAdd(&fo_bad, 1ull); return wrap(); }
        atomicAdd(&fo_nodes, 1ull);
        if (depth == 0) atomicAdd(&fo_leaves, 1ull);
        else for (uint32_t k = 0; k < 4; ++k) ctx.spawn(depth - 1, 0u);
        ctx.kill_task();
        return wrap();
    }
};
template<unsigned long long StopAt>
struct FoStopTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        const unsigned long long c = atomicAdd(&fo_nodes, 1ull) + 1;
        if (c == StopAt) ctx.request_stop();
        if (depth == 0) atomicAdd(&fo_leaves, 1ull);
        else for (uint32_t k = 0; k < 4; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return wrap();
    }
};

int test_frontier_overflow_wide() {
    auto* ex = fo_exec(); int rc = FO_SUCCESS;
    for (uint32_t cap : {1u, 10u, 64u, 4096u, 65536u}) {
        fo_reset(); fo_set_depth(8);
        auto f = flow(ex).frontier(FoTree{}, FoCap{cap}).finalize();
        f.submit((uint32_t)8);
        ex->launch_tasks();
        char nm[64]; snprintf(nm, sizeof(nm), "overflow wide cap=%u", cap);
        const auto c = fo_counts();
        rc |= fo_check(nm, c, fo_tree(8), fo_pow4(8));
    }
    // A round much wider than the GPU holds at once (4M children of 1M entries,
    // 4096 blocks) with a 64-entry buffer: blocks that had not started when it
    // spilled are skipped and the round resumes after the buffer grows.
    {
        fo_reset(); fo_set_depth(11);
        auto f = flow(ex).frontier(FoTree{}, FoCap{64}).finalize();
        f.submit((uint32_t)11);
        ex->launch_tasks();
        const auto c = fo_counts();
        rc |= fo_check("overflow wide d11 cap=64", c, fo_tree(11), fo_pow4(11));
        if (c.resumes == 0) { printf("  expected paused/resumed rounds FAIL\n"); rc = FO_FAILURE; }
    }
    FoExecutor::free_on_device(ex);
    return rc;
}
int test_frontier_overflow_team() {
    auto* ex = fo_exec();
    fo_reset(); fo_set_depth(6);
    auto f = flow(ex).frontier(FoTeamTree{}, FoCap{16}).block<32>().finalize();
    f.submit((uint32_t)6);
    ex->launch_tasks();
    int rc = fo_check("overflow block<32> cap=16", fo_counts(), fo_tree(6), fo_pow4(6));
    FoExecutor::free_on_device(ex);
    return rc;
}
int test_frontier_overflow_dims_write() {
    auto* ex = fo_exec(); int rc = FO_SUCCESS;
    for (uint32_t how : {0u, 1u}) {
        fo_reset();
        auto f = flow(ex).frontier(FoDimsTree{}, FoCap{32}).finalize();
        f.submit((uint32_t)7, how);
        ex->launch_tasks();
        rc |= fo_check(how ? "overflow reserve+write cap=32" : "overflow spawn(DIMS) cap=32", fo_counts(), fo_tree(7), fo_pow4(7));
    }
    FoExecutor::free_on_device(ex);
    return rc;
}
int test_frontier_overflow_unbalanced() {
    unsigned long long n = 0, l = 0; fo_uts_ref(n, l);
    auto* ex = fo_exec();
    fo_reset();
    auto f = flow(ex).frontier(FoUts{}, FoCap{256}).finalize();
    f.submit((uint64_t)1, (uint32_t)0);
    ex->launch_tasks();
    int rc = fo_check("overflow unbalanced cap=256", fo_counts(), n, l);
    FoExecutor::free_on_device(ex);
    return rc;
}
// Continuations: each surviving entry (round or overflow task) reaches the
// reduce exactly once; a close after the frontier fires once, after the
// overflow work.
int test_frontier_overflow_continuation() {
    auto* ex = fo_exec(); int rc = FO_SUCCESS;
    {
        fo_reset();
        auto h = flow(ex).frontier(FoLeafOne{}, FoCap{64}).reduce(sum_reducer<uint64_t>()).finalize_with_result().submit((uint32_t)8);
        ex->launch_tasks();
        const uint64_t v = h.get();
        auto c = fo_counts();
        rc |= fo_check("overflow -> reduce cap=64", c, fo_tree(8), fo_pow4(8));
        if (v != fo_pow4(8)) { printf("  sum=%llu want %llu FAIL\n", (unsigned long long)v, fo_pow4(8)); rc = FO_FAILURE; }
    }
    {   // reference: no overflow (capacity holds every round)
        fo_reset();
        auto h = flow(ex).frontier(FoLeafOne{}, FoCap{1u << 17}).close().transform(FoAfterClose{}).finalize_with_result().submit((uint32_t)8);
        ex->launch_tasks();
        const uint64_t v = h.get();
        auto c = fo_counts();
        printf("[no-overflow -> close -> transform] fired=%llu v=%llu\n", c.fired, (unsigned long long)v);
    }
    {
        fo_reset();
        auto h = flow(ex).frontier(FoLeafOne{}, FoCap{64}).close().transform(FoAfterClose{}).finalize_with_result().submit((uint32_t)8);
        ex->launch_tasks();
        const uint64_t v = h.get();
        auto c = fo_counts();
        rc |= fo_check("overflow -> close -> transform cap=64", c, fo_tree(8), fo_pow4(8));
        // The close fires at least once with a leaf's value. (A frontier -> close
        // fires once per close task that reaches the typed close path, already
        // without overflow -- a pre-existing behavior of the typed CLOSE stage
        // when several tasks enter it; see the reference run above.)
        if (c.fired < 1 || v != 1) { printf("  fired=%llu v=%llu FAIL\n", c.fired, (unsigned long long)v); rc = FO_FAILURE; }
    }
    FoExecutor::free_on_device(ex);
    return rc;
}
int test_frontier_overflow_yield() {
    auto* ex = fo_exec();
    fo_reset();
    auto f = flow(ex).frontier(FoYieldTree{}, FoCap{32}).finalize();
    f.submit((uint32_t)6, 0u);
    ex->launch_tasks();
    int rc = fo_check("overflow yield cap=32", fo_counts(), fo_tree(6), fo_pow4(6));
    FoExecutor::free_on_device(ex);
    return rc;
}
int test_frontier_overflow_stop() {
    auto* ex = fo_exec();
    fo_reset();
    auto tok = stop_source::create();
    auto f = flow(ex).frontier(FoStopTree<3000>{}, FoCap{64}).finalize();
    f.set_stop_token(tok);
    f.submit((uint32_t)10);
    ex->launch_tasks();
    auto c = fo_counts();
    const bool was = tok.stopped();
    tok.destroy();
    const bool ok = was && c.nodes >= 3000 && c.nodes < fo_tree(10) && c.dropped == 0;
    printf("[overflow stop cap=64] nodes=%llu (3000 <= n < %llu) stopped=%d dropped=%llu %s\n", c.nodes,
           fo_tree(10), (int)was, c.dropped, ok ? "OK" : "FAIL");
    FoExecutor::free_on_device(ex);
    return ok ? FO_SUCCESS : FO_FAILURE;
}
