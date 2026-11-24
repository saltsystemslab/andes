// Flow control and frontier extensions: growable frontier buffers, try_reserve,
// team reservation, FrontierContext accessors, cancel tokens and deadlines
// (frontier / wave / recurse), andes::deadline, andes::warp, owned_span.
#include "flow_control_wrapper.h"
// Short heartbeat so folded recursion in RecurseHeartbeat is sure to split.
#define ANDES_RECURSE_HEARTBEAT_NS 20000
#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

using namespace andes;
using FcExecutor = Executor<GpuTaskBase*, 256>;

inline void fc_ensure_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        initialized = true;
    }
}
static FcExecutor* fc_make_executor() {
    return FcExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);   // default executor smem
}

inline __device__ unsigned long long fc_count = 0;
inline __device__ unsigned long long fc_bad = 0;
inline __device__ unsigned long long fc_aux = 0;
static __global__ void fc_reset() { fc_count = 0; fc_bad = 0; fc_aux = 0; }
static void fc_reset_host() { fc_reset<<<1, 1>>>(); cudaDeviceSynchronize(); }
static unsigned long long fc_read(const unsigned long long& sym) {
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, sym, sizeof(v));
    return v;
}

struct FcCap {
    uint32_t cap;
    template <typename... A> __device__ uint32_t operator()(A...) const { return cap; }
};

// ---------------------------------------------------------------------------
// Growth
// ---------------------------------------------------------------------------
// Full binary tree of the given depth; checks the accessors on the way.
struct FcBinaryTree {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth, uint32_t round) {
        atomicAdd(&fc_count, 1ull);
        if (ctx.round() != round) atomicAdd(&fc_bad, 1ull);
        if (ctx.frontier_width() != (1u << round)) atomicAdd(&fc_bad, 1ull);
        if (ctx.next_capacity() != 0xFFFFFFFFu) atomicAdd(&fc_bad, 1ull);
        if (ctx.initial_capacity() != 16u) atomicAdd(&fc_bad, 1ull);
        if (depth > 0) {
            if (!ctx.spawn(depth - 1, round + 1)) atomicAdd(&fc_bad, 1ull);
            if (!ctx.spawn(depth - 1, round + 1)) atomicAdd(&fc_bad, 1ull);
        }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_frontier_grows() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    frontier_dropped(true);
    auto f = flow(ex).frontier(FcBinaryTree{}, FcCap{16}).finalize();
    f.submit((uint32_t)16, (uint32_t)0);   // 2^17 - 1 nodes, widest round 65536 vs capacity 16
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto n = fc_read(fc_count), bad = fc_read(fc_bad);
    const auto dropped = frontier_dropped(true);
    printf("frontier_grows: nodes=%llu (expect %u) bad=%llu dropped=%llu\n", n, (1u << 17) - 1, bad, dropped);
    FcExecutor::free_on_device(ex);
    return (n == (1u << 17) - 1 && bad == 0 && dropped == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// Capacity 8: the seed reserves 60000 slots (within the initial growth
// headroom), and every child reserves 3 more in the next round (3x growth,
// covered by the controller's between-round headroom). Nothing is dropped.
struct FcBigReserve {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n) {
        atomicAdd(&fc_count, 1ull);
        if (n > 0) {
            const uint32_t base = ctx.reserve(n);
            const uint32_t child = (n == 60000u) ? 3u : 0u;
            for (uint32_t i = 0; i < n; ++i)
                if (!ctx.write(base + i, child)) atomicAdd(&fc_bad, 1ull);
        }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_frontier_grows_reserve_write() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto f = flow(ex).frontier(FcBigReserve{}, FcCap{8}).finalize();
    f.submit((uint32_t)60000);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto n = fc_read(fc_count), bad = fc_read(fc_bad);
    printf("frontier_grows_reserve_write: entries=%llu (expect 240001) bad=%llu\n", n, bad);
    FcExecutor::free_on_device(ex);
    return (n == 240001 && bad == 0 && frontier_dropped(true) == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// try_reserve: a request that cannot fit fails without reserving; one that fits works.
struct FcTryReserve {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t kind) {
        atomicAdd(&fc_count, 1ull);
        if (kind == 1) {
            ctx.spawn((uint32_t)0);                                 // next_count = 1
            uint32_t base = 77;
            if (ctx.try_reserve(0xFFFFFFFFu, base)) atomicAdd(&fc_bad, 1ull);   // 1 + 2^32-1 > limit
            if (base != 77) atomicAdd(&fc_bad, 1ull);
            if (ctx.next_count() != 1u) atomicAdd(&fc_bad, 1ull);   // nothing reserved
            if (!ctx.try_reserve(5000, base)) atomicAdd(&fc_bad, 1ull);
            if (base != 1u) atomicAdd(&fc_bad, 1ull);
            for (uint32_t i = 0; i < 5000; ++i) ctx.write(base + i, (uint32_t)0);
            uint32_t b0 = 0;
            if (!ctx.try_reserve(0, b0)) atomicAdd(&fc_bad, 1ull);  // empty request succeeds
        }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_frontier_try_reserve() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto f = flow(ex).frontier(FcTryReserve{}, FcCap{64}).finalize();
    f.submit((uint32_t)1);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto n = fc_read(fc_count), bad = fc_read(fc_bad);
    printf("frontier_try_reserve: entries=%llu (expect 5002) bad=%llu\n", n, bad);
    FcExecutor::free_on_device(ex);
    return (n == 5002 && bad == 0 && frontier_dropped(true) == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// Warp-cooperative entries: each 32-lane entry reserves (lane % 3) children per
// lane with reserve_team, and lane 0 makes a team try_reserve of 2 more.
struct FcTeamEntry {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        if (lane == 0) atomicAdd(&fc_count, 1ull);
        if (depth > 0) {
            const uint32_t mine = lane % 3;
            const uint32_t base = ctx.reserve_team(team, mine);
            for (uint32_t i = 0; i < mine; ++i)
                if (!ctx.write(base + i, (uint32_t)0)) atomicAdd(&fc_bad, 1ull);
            uint32_t b2 = 0;
            const bool ok = ctx.try_reserve_team(team, 2, b2);
            const uint32_t b_lane0 = team.shfl(b2, 0);
            if (!ok || b2 != b_lane0) atomicAdd(&fc_bad, 1ull);
            if (ok && lane < 2) ctx.write(b2 + lane, (uint32_t)0);
        }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_frontier_team_reserve() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    // Per lane: 0,1,2 repeating -> sum over 32 lanes = 31 children + 2 = 33.
    auto f = flow(ex).frontier(FcTeamEntry{}, FcCap{4}).block<32>().finalize();
    f.submit((uint32_t)1);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto n = fc_read(fc_count), bad = fc_read(fc_bad);
    printf("frontier_team_reserve: entries=%llu (expect 34) bad=%llu\n", n, bad);
    FcExecutor::free_on_device(ex);
    return (n == 34 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// Cancellation
// ---------------------------------------------------------------------------
// An effectively unbounded binary tree; the entry that sees the count pass the
// threshold cancels the flow.
struct FcCancelTree {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) {
        const unsigned long long c = atomicAdd(&fc_count, 1ull) + 1;
        if (c == 10000ull) ctx.request_stop();
        if (ctx.stop_requested()) atomicAdd(&fc_aux, 1ull);
        if (depth > 0) { ctx.spawn(depth - 1); ctx.spawn(depth - 1); }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_cancel_frontier() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto tok = stop_source::create();
    auto f = flow(ex).frontier(FcCancelTree{}, FcCap{1024}).finalize();
    f.set_stop_token(tok);
    f.submit((uint32_t)40);   // 2^41 nodes without the cancel
    ex->launch_tasks();
    cudaDeviceSynchronize();
    stop_reason reason = stop_reason::none;
    const bool was = tok.stopped(&reason);
    const auto n = fc_read(fc_count);
    printf("cancel_frontier: nodes=%llu (10000 <= n < 32768) cancelled=%d reason=%u\n", n, (int)was, (unsigned)reason);
    tok.destroy();
    FcExecutor::free_on_device(ex);
    return (was && reason == stop_reason::requested && n >= 10000 && n < 32768) ? TEST_SUCCESS : TEST_FAILURE;
}

// An endless chain stopped by a deadline on the token.
struct FcEndlessChain {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t v) {
        atomicAdd(&fc_count, 1ull);
        ctx.spawn(v + 1);
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_deadline_frontier() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto tok = stop_source::create();
    auto f = flow(ex).frontier(FcEndlessChain{}, FcCap{4}).finalize();
    f.set_stop_token(tok);
    tok.set_deadline_from_now(50.0);
    auto t0 = std::chrono::steady_clock::now();
    f.submit((uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stop_reason reason = stop_reason::none;
    const bool was = tok.stopped(&reason);
    const auto n = fc_read(fc_count);
    printf("deadline_frontier: rounds=%llu wall=%.1f ms cancelled=%d reason=%u\n", n, ms, (int)was, (unsigned)reason);
    // Reuse after reset: a 0-depth run finishes normally and is not cancelled.
    tok.reset();
    fc_reset_host();
    auto g = flow(ex).frontier(FcBinaryTree{}, FcCap{16}).finalize();
    g.set_stop_token(tok);
    g.submit((uint32_t)3, (uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const bool was2 = tok.stopped();
    const auto n2 = fc_read(fc_count);
    tok.destroy();
    FcExecutor::free_on_device(ex);
    return (was && reason == stop_reason::deadline && n > 10 && ms < 5000.0 && !was2 && n2 == 15) ? TEST_SUCCESS : TEST_FAILURE;
}

// Wave: the selector never stops; task 0 of wave 100 cancels through the token
// passed as an argument. Waves 101+ (already issued in the batch) skip.
struct FcWaveBody {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, stop_token tok, uint32_t wave) {
        if (ctx.get_task_id() == 0) {
            atomicAdd(&fc_count, 1ull);
            if (wave == 100) tok.request_stop();
        }
        return wrap();
    }
};
struct FcWaveForever {
    __device__ uint32_t operator()(stop_token&, uint32_t& wave) {
        wave++;
        return 64u;
    }
};

int test_fc_cancel_wave() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto tok = stop_source::create();
    auto f = flow(ex).wave(FcWaveBody{}, FcWaveForever{}).finalize();
    f.set_stop_token(tok);
    f.submit(tok.token(), (uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto n = fc_read(fc_count);
    const bool was = tok.stopped();
    // The issuer checks before each batch of up to 32 waves, so the batch that
    // contains wave 100 still completes.
    printf("cancel_wave: waves=%llu (101 <= n <= 133) cancelled=%d\n", n, (int)was);
    tok.destroy();
    FcExecutor::free_on_device(ex);
    return (was && n >= 101 && n <= 133) ? TEST_SUCCESS : TEST_FAILURE;
}

// Recurse: unbounded binary recursion cancelled from inside after 2000 calls.
// Every node that ran contributes 1 downstream; skipped (cancelled) nodes
// contribute nothing, so the reduced total equals the number of bodies run.
struct FcRecurseTree {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t depth) const {
        const unsigned long long c = atomicAdd(&fc_count, 1ull) + 1;
        if (c == 2000ull) ctx.request_stop();
        if (depth < 40) {
            ctx.subtask(FcRecurseTree{}, depth + 1);
            ctx.subtask(FcRecurseTree{}, depth + 1);
        }
        return wrap(depth);
    }
};
struct FcOne { template <typename Ctx> __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t) const { return wrap((uint64_t)1); } };
struct FcSum {
    uint64_t state;
    uint32_t finalized_flag;
    __device__ FcSum() : state(0), finalized_flag(0) {}
    __device__ static constexpr uint64_t default_value() { return 0; }
    template <typename Ctx>
    __device__ uint64_t operator()(Ctx&, uint64_t value) {
        return atomicAdd((unsigned long long*)&state, (unsigned long long)value);
    }
    __device__ bool try_finalize() { return atomicCAS(&finalized_flag, 0u, 1u) == 0; }
    __device__ uint64_t get_result() const { return state; }
};

int test_fc_cancel_recurse() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto tok = stop_source::create();
    auto f = flow(ex).recurse(FcRecurseTree{}).transform(FcOne{}).reduce(FcSum{}).finalize_with_result();
    f.set_stop_token(tok);
    auto h = f.submit((uint64_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t total = h.get();
    const auto n = fc_read(fc_count);
    const bool was = tok.stopped();
    printf("cancel_recurse: bodies=%llu (2000 <= n < 65536) reduced=%llu (expect = bodies) cancelled=%d\n",
           n, (unsigned long long)total, (int)was);
    tok.destroy();
    FcExecutor::free_on_device(ex);
    return (was && n >= 2000 && n < 65536 && total == n) ? TEST_SUCCESS : TEST_FAILURE;
}

// Host-side cancel of a running flow (an endless chain), from another thread of
// control: the host waits 30 ms, then cancels.
int test_fc_host_cancel() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto tok = stop_source::create();
    auto f = flow(ex).frontier(FcEndlessChain{}, FcCap{4}).finalize();
    f.set_stop_token(tok);
    f.submit((uint32_t)0);
    ex->launch_tasks_async();
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 30.0) {}
    tok.request_stop();
    ex->wait();
    stop_reason reason = stop_reason::none;
    const bool was = tok.stopped(&reason);
    printf("host_cancel: rounds=%llu cancelled=%d reason=%u\n", fc_read(fc_count), (int)was, (unsigned)reason);
    tok.destroy();
    FcExecutor::free_on_device(ex);
    return (was && reason == stop_reason::requested) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// Stop scopes: hierarchy, subflow inheritance, yield
// ---------------------------------------------------------------------------
// Endless chain that stops its own scope after `limit` rounds (0 = never).
struct FcChainStopAt {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t v, uint32_t limit, unsigned long long* counter) {
        atomicAdd(counter, 1ull);
        if (limit != 0 && v + 1 == limit) ctx.request_stop();
        ctx.spawn(v + 1, limit, counter);
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_stop_tree() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    auto group = stop_source::create();
    auto a = group.child(), b = group.child();
    unsigned long long* d_cnt; cudaMalloc(&d_cnt, 2 * sizeof(unsigned long long));
    cudaMemset(d_cnt, 0, 2 * sizeof(unsigned long long));
    auto fa = flow(ex).frontier(FcChainStopAt{}, FcCap{4}).finalize();
    auto fb = flow(ex).frontier(FcChainStopAt{}, FcCap{4}).finalize();
    fa.set_stop_token(a);
    fb.set_stop_token(b);
    group.set_deadline_from_now(60.0);
    fa.submit((uint32_t)0, (uint32_t)1000, d_cnt);      // stops itself (scope a) after 1000 rounds
    fb.submit((uint32_t)0, (uint32_t)0, d_cnt + 1);     // runs until the group's deadline
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned long long n[2]; cudaMemcpy(n, d_cnt, sizeof(n), cudaMemcpyDeviceToHost);
    stop_reason ra{}, rb{}, rg{};
    const bool sa = a.stopped(&ra), sb = b.stopped(&rb), sg = group.stopped(&rg);
    printf("stop_tree: a rounds=%llu reason=%u | b rounds=%llu reason=%u | group stopped=%d reason=%u\n",
           n[0], (unsigned)ra, n[1], (unsigned)rb, (int)sg, (unsigned)rg);
    a.destroy(); b.destroy(); group.destroy(); cudaFree(d_cnt);
    FcExecutor::free_on_device(ex);
    return (sa && ra == stop_reason::requested && n[0] >= 1000 && n[0] <= 1001 &&
            sb && rb == stop_reason::ancestor && n[1] > 1000 &&
            sg && rg == stop_reason::deadline) ? TEST_SUCCESS : TEST_FAILURE;
}

// A subflow (an endless frontier) inherits the launching flow's stop scope.
int test_fc_stop_subflow() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto src = stop_source::create();
    auto inner = flow(ex).frontier(FcEndlessChain{}, FcCap{4});
    auto f = flow(ex).subflow(inner).finalize();
    f.set_stop_token(src);
    src.set_deadline_from_now(30.0);
    auto t0 = std::chrono::steady_clock::now();
    f.submit((uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stop_reason r{};
    unsigned long long skipped = 0;
    const bool st = src.stopped(&r, &skipped);
    const auto n = fc_read(fc_count);
    printf("stop_subflow: rounds=%llu wall=%.1f ms stopped=%d reason=%u skipped=%llu\n", n, ms, (int)st, (unsigned)r, skipped);
    src.destroy();
    FcExecutor::free_on_device(ex);
    return (st && r == stop_reason::deadline && n > 10 && ms < 5000.0) ? TEST_SUCCESS : TEST_FAILURE;
}

// Long entries work in ~20 us slices and yield; the total work is exact.
// With `stop_after_yields` > 0 an entry stops the flow once that many yields
// happened, after which yields reschedule nothing.
__device__ __forceinline__ void fc_spin_ns(unsigned long long ns) {
    const unsigned long long t0 = deadline::now_ns();
    while (deadline::now_ns() - t0 < ns) {}
}
struct FcSlicedWork {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t remaining, uint32_t stop_after_yields) {
        if (remaining == 0xFFFFFFFFu) {                       // seed: 64 workers of 4000 units
            for (int i = 0; i < 64; ++i) ctx.spawn((uint32_t)4000, stop_after_yields);
            ctx.kill_task();
            return wrap();
        }
        time_slice slice(20'000);
        unsigned long long done = 0;
        while (remaining > 0) {
            fc_spin_ns(50);
            --remaining; ++done;
            if (remaining > 0 && slice.expired()) {
                atomicAdd(&fc_count, done);
                const unsigned long long y = atomicAdd(&fc_aux, 1ull) + 1;
                if (stop_after_yields != 0 && y == stop_after_yields) ctx.request_stop();
                ctx.yield(remaining, stop_after_yields);
                return wrap();
            }
        }
        atomicAdd(&fc_count, done);
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_frontier_yield() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto f = flow(ex).frontier(FcSlicedWork{}, FcCap{128}).finalize();
    f.submit((uint32_t)0xFFFFFFFFu, (uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto units = fc_read(fc_count), yields = fc_read(fc_aux), bad = fc_read(fc_bad);
    printf("frontier_yield: units=%llu (expect %u) yields=%llu bad=%llu\n", units, 64u * 4000u, yields, bad);
    // Same, stopped after 64 yields: less work, rescheduling stops, skips are counted.
    fc_reset_host();
    auto src = stop_source::create();
    auto g = flow(ex).frontier(FcSlicedWork{}, FcCap{128}).finalize();
    g.set_stop_token(src);
    g.submit((uint32_t)0xFFFFFFFFu, (uint32_t)64);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto units2 = fc_read(fc_count), bad2 = fc_read(fc_bad);
    stop_reason r{};
    unsigned long long skipped = 0;
    const bool st = src.stopped(&r, &skipped);
    printf("frontier_yield_stop: units=%llu (< %u) stopped=%d reason=%u skipped=%llu bad=%llu\n",
           units2, 64u * 4000u, (int)st, (unsigned)r, skipped, bad2);
    src.destroy();
    FcExecutor::free_on_device(ex);
    return (units == 64ull * 4000ull && yields > 64 && bad == 0 &&
            st && r == stop_reason::requested && units2 < 64ull * 4000ull && skipped > 0 && bad2 == 0)
               ? TEST_SUCCESS : TEST_FAILURE;
}

// recurse yield: 8 chains of 50 slices each; only each chain's final task
// contributes downstream (yielded tasks are killed), so the reduce sees 8.
struct FcRecurseSliced {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t remaining) const {
        if (remaining == 1000) {                              // root: start 8 chains
            for (int i = 0; i < 8; ++i) ctx.subtask(FcRecurseSliced{}, (uint64_t)50);
            ctx.kill_task();
            return wrap(remaining);
        }
        if (remaining > 0) {
            atomicAdd(&fc_aux, 1ull);
            ctx.yield(FcRecurseSliced{}, remaining - 1);
            return wrap(remaining);
        }
        atomicAdd(&fc_count, 1ull);
        return wrap((uint64_t)0);
    }
};

int test_fc_recurse_yield() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    auto f = flow(ex).recurse(FcRecurseSliced{}).transform(FcOne{}).reduce(FcSum{}).finalize_with_result();
    auto h = f.submit((uint64_t)1000);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t total = h.get();
    const auto finals = fc_read(fc_count), yields = fc_read(fc_aux);
    printf("recurse_yield: reduced=%llu (expect 8) finals=%llu yields=%llu (expect 400)\n",
           (unsigned long long)total, finals, yields);
    FcExecutor::free_on_device(ex);
    return (total == 8 && finals == 8 && yields == 400) ? TEST_SUCCESS : TEST_FAILURE;
}

// Heartbeat promotion: a binary tree under .saturate<1024>() folds inline once
// 1024 tasks are live (depth 10, so each folded subtree has ~2047 nodes x 100
// ns); folding tasks split after 20 us. Leaves contribute 1 (internal nodes
// kill themselves, as in n_queens_naive), so the reduce must see exactly 2^20.
struct FcHbTree {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth) const {
        fc_spin_ns(100);
        if (depth == 0) return wrap((uint64_t)1);
        ctx.subtask(FcHbTree{}, depth - 1);
        ctx.subtask(FcHbTree{}, depth - 1);
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

int test_fc_recurse_heartbeat() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    heartbeat_splits(true);
    auto f = flow(ex).recurse(FcHbTree{}).template saturate<1024>().reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    auto h = f.submit((uint32_t)20);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t total = h.get();
    const auto splits = heartbeat_splits(true);
    printf("recurse_heartbeat: leaves=%llu (expect %u) splits=%llu\n", (unsigned long long)total, 1u << 20, splits);
    FcExecutor::free_on_device(ex);
    return (total == (1u << 20) && splits > 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// The same heartbeat promotion for a close fold (recurse -> close, no reducer):
// the work is a leaf counter, every node is killed.
inline __device__ unsigned long long fc_hb_leaves = 0;
struct FcHbCloseTree {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        fc_spin_ns(100);
        if (depth == 0) atomicAdd(&fc_hb_leaves, 1ull);
        else { ctx.subtask(FcHbCloseTree{}, depth - 1); ctx.subtask(FcHbCloseTree{}, depth - 1); }
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_recurse_heartbeat_close() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    heartbeat_splits(true);
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(fc_hb_leaves, &z, sizeof(z));
    auto f = flow(ex).recurse(FcHbCloseTree{}).template saturate<1024>().close().finalize();
    f.submit((uint32_t)20);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto leaves = fc_read(fc_hb_leaves);
    const auto splits = heartbeat_splits(true);
    printf("recurse_heartbeat_close: leaves=%llu (expect %u) splits=%llu\n", leaves, 1u << 20, splits);
    FcExecutor::free_on_device(ex);
    return (leaves == (1u << 20) && splits > 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// Regression: a legacy accumulator reducer (atomic operator(), no static
// combine) under .saturate<1024>(). It used to be folded through a LOCAL
// instance (atomics on local memory) and returned 1024 instead of 2^depth.
int test_fc_saturate_legacy_reducer() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    auto f = flow(ex).recurse(FcHbTree{}).template saturate<1024>().reduce(FcSum{}).finalize_with_result();
    auto h = f.submit((uint32_t)16);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t total = h.get();
    printf("saturate_legacy_reducer: leaves=%llu (expect %u)\n", (unsigned long long)total, 1u << 16);
    FcExecutor::free_on_device(ex);
    return (total == (1u << 16)) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// Stackless coroutines (utils/coro.cuh): resume at the yield point
// ---------------------------------------------------------------------------
inline __device__ unsigned long long fc_coro_init = 0, fc_coro_mid = 0, fc_coro_done = 0, fc_coro_slices = 0;
static __global__ void fc_coro_reset() { fc_coro_init = fc_coro_mid = fc_coro_done = fc_coro_slices = 0; }

// Three phases: A (2000 units, time-sliced), an unconditional yield, B (1000
// units, time-sliced). init / mid / done code must each run once per entry, and
// each phase must resume exactly where it left off.
struct FcCoroState : andes::coro_state {
    uint32_t i, a_done, b_done, order;
};
struct FcCoroEntry {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcCoroState st) {
        if (st.order == 0xFFFFFFFFu) {                 // seed: 64 workers
            for (int w = 0; w < 64; ++w) ctx.spawn(FcCoroState{});
            ctx.kill_task();
            return wrap();
        }
        time_slice slice(10'000);
        atomicAdd(&fc_coro_slices, 1ull);
        ANDES_CORO_BEGIN(st);
            atomicAdd(&fc_coro_init, 1ull);            // once
            st.order = 1;
            for (st.i = 0; st.i < 2000; ++st.i) {
                fc_spin_ns(50);
                ++st.a_done;
                if (slice.expired()) ANDES_CORO_YIELD(ctx, st);
            }
            if (st.order != 1) atomicAdd(&fc_bad, 1ull);
            st.order = 2;
            atomicAdd(&fc_coro_mid, 1ull);             // once, between the phases
            ANDES_CORO_YIELD(ctx, st);
            if (st.order != 2) atomicAdd(&fc_bad, 1ull);
            for (st.i = 0; st.i < 1000; ++st.i) {
                fc_spin_ns(50);
                ++st.b_done;
                if (slice.expired()) ANDES_CORO_YIELD(ctx, st);
            }
            if (st.a_done != 2000 || st.b_done != 1000) atomicAdd(&fc_bad, 1ull);
            atomicAdd(&fc_coro_done, 1ull);            // once
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

static void fc_coro_read(unsigned long long* v) {
    cudaMemcpyFromSymbol(&v[0], fc_coro_init, 8); cudaMemcpyFromSymbol(&v[1], fc_coro_mid, 8);
    cudaMemcpyFromSymbol(&v[2], fc_coro_done, 8); cudaMemcpyFromSymbol(&v[3], fc_coro_slices, 8);
}

int test_fc_coro_frontier() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host(); fc_coro_reset<<<1, 1>>>(); cudaDeviceSynchronize();
    auto f = flow(ex).frontier(FcCoroEntry{}, FcCap{128}).finalize();
    FcCoroState seed{}; seed.order = 0xFFFFFFFFu;
    f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    printf("coro_frontier: init=%llu mid=%llu done=%llu (expect 64 each) invocations=%llu (> 3 per entry) bad=%llu\n",
           v[0], v[1], v[2], v[3], bad);
    FcExecutor::free_on_device(ex);
    return (v[0] == 64 && v[1] == 64 && v[2] == 64 && v[3] > 3 * 64 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// recurse form: ANDES_CORO_YIELD_AS(ctx, st, Functor{}, st); 8 chains, each a
// loop of 50 steps that yields every 5, then contributes 1 downstream.
struct FcCoroRecState : andes::coro_state { uint32_t i, steps; };
struct FcCoroRec {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcCoroRecState st) const {
        if (st.steps == 0xFFFFFFFFu) {
            for (int c = 0; c < 8; ++c) ctx.subtask(FcCoroRec{}, FcCoroRecState{});
            ctx.kill_task();
            return wrap((uint64_t)0);
        }
        ANDES_CORO_BEGIN(st);
            atomicAdd(&fc_coro_init, 1ull);
            for (st.i = 0; st.i < 50; ++st.i) {
                ++st.steps;
                if (st.i % 5 == 4) ANDES_CORO_YIELD_AS(ctx, st, FcCoroRec{}, st);
            }
            if (st.steps != 50) atomicAdd(&fc_bad, 1ull);
            atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        return wrap((uint64_t)1);
    }
};

int test_fc_coro_recurse() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host(); fc_coro_reset<<<1, 1>>>(); cudaDeviceSynchronize();
    auto f = flow(ex).recurse(FcCoroRec{}).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    FcCoroRecState seed{}; seed.steps = 0xFFFFFFFFu;
    auto h = f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t total = h.get();
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    printf("coro_recurse: reduced=%llu (expect 8) init=%llu done=%llu (expect 8) bad=%llu\n",
           (unsigned long long)total, v[0], v[2], bad);
    FcExecutor::free_on_device(ex);
    return (total == 8 && v[0] == 8 && v[2] == 8 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// A stop in the middle: no entry finishes phase B, every entry ends (the flow
// drains), and init ran exactly once per entry.
struct FcCoroStopEntry {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcCoroState st) {
        if (st.order == 0xFFFFFFFFu) {
            for (int w = 0; w < 64; ++w) ctx.spawn(FcCoroState{});
            ctx.kill_task();
            return wrap();
        }
        time_slice slice(10'000);
        const unsigned long long s = atomicAdd(&fc_coro_slices, 1ull) + 1;
        if (s == 200) ctx.request_stop();
        ANDES_CORO_BEGIN(st);
            atomicAdd(&fc_coro_init, 1ull);
            for (st.i = 0; st.i < 1000000; ++st.i) {    // far longer than the stop allows
                fc_spin_ns(50);
                if (slice.expired()) ANDES_CORO_YIELD(ctx, st);
            }
            atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_stop() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host(); fc_coro_reset<<<1, 1>>>(); cudaDeviceSynchronize();
    auto src = stop_source::create();
    auto f = flow(ex).frontier(FcCoroStopEntry{}, FcCap{128}).finalize();
    f.set_stop_token(src);
    FcCoroState seed{}; seed.order = 0xFFFFFFFFu;
    f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned long long v[4]; fc_coro_read(v);
    stop_reason r{};
    const bool st = src.stopped(&r);
    printf("coro_stop: init=%llu (expect 64) done=%llu (expect 0) slices=%llu stopped=%d reason=%u\n",
           v[0], v[2], v[3], (int)st, (unsigned)r);
    src.destroy();
    FcExecutor::free_on_device(ex);
    return (v[0] == 64 && v[2] == 0 && st && r == stop_reason::requested) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// andes::deadline
// ---------------------------------------------------------------------------
static __global__ void fc_deadline_kernel(deadline host_dl, unsigned long long* out) {
    const deadline none = deadline::none();
    if (none.expired() || none.is_set()) atomicAdd(&fc_bad, 1ull);
    const deadline d = deadline::from_now_ms(2.0);
    const unsigned long long t0 = deadline::now_ns();
    const unsigned long long r0 = d.remaining_ns();
    while (!d.expired()) {}
    const unsigned long long t1 = deadline::now_ns();
    if (d.remaining_ns() != 0ull) atomicAdd(&fc_bad, 1ull);
    if (r0 == 0ull || r0 > 2000000ull) atomicAdd(&fc_bad, 1ull);
    out[0] = t1 - t0;
    out[1] = host_dl.expired() ? 1ull : 0ull;
}

int test_fc_deadline_helper() {
    fc_reset_host();
    unsigned long long* d_out; cudaMalloc(&d_out, 2 * sizeof(unsigned long long));
    const deadline far = deadline::from_now_ms_host(60000.0);
    fc_deadline_kernel<<<1, 1>>>(far, d_out);
    unsigned long long h[2] = {0, 0};
    cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    const auto bad = fc_read(fc_bad);
    printf("deadline_helper: waited %.3f ms (>= 2) far_expired=%llu bad=%llu\n", h[0] / 1e6, h[1], bad);
    return (h[0] >= 2000000ull && h[1] == 0 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// andes::warp
// ---------------------------------------------------------------------------
static __global__ void fc_warp_kernel(const int* in, int n, int* compacted, uint32_t* cursor,
                                      int* local_out, int* results) {
    const uint32_t lane = warp::lane_id();
    // compact: keep odd values, all warps of the block append to one buffer
    for (int base = blockIdx.x * blockDim.x + (threadIdx.x & ~31); base < n; base += gridDim.x * blockDim.x) {
        const int i = base + (int)lane;
        const bool in_range = i < n;
        const int v = in_range ? in[i] : 0;
        warp::compact(in_range && (v & 1), v, compacted, cursor, warp::FULL_MASK);
    }
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    // compact_local: warp-private, order preserved
    uint32_t cur = 0;
    for (int base = 0; base < 64; base += 32) {
        const int v = in[base + (int)lane];
        warp::compact_local((v % 3) == 0, v, local_out, cur, warp::FULL_MASK);
    }
    if (lane == 0) results[0] = (int)cur;
    // argmax / argmin with ties (values lane % 5, valid for even lanes)
    const int val = (int)(lane % 5);
    const auto mx = warp::argmax(val, lane, (lane % 2) == 0);
    const auto mn = warp::argmin(val, lane, (lane % 2) == 0);
    if (lane == 0) { results[1] = mx.value; results[2] = (int)mx.index; results[3] = mn.value; results[4] = (int)mn.index; }
    const auto none = warp::argmax(val, lane, false);
    if (lane == 0) results[5] = (int)none.index;
    // scans
    int total = 0;
    const int ex = warp::exclusive_scan((int)lane + 1, &total);
    if (ex != (int)(lane * (lane + 1) / 2)) atomicAdd(&fc_bad, 1ull);
    if (total != 528 || warp::sum(1) != 32) atomicAdd(&fc_bad, 1ull);
    // first / last lane
    if (warp::first_lane(lane >= 7) != 7 || warp::last_lane(lane <= 20) != 20 || warp::first_lane(false) != -1)
        atomicAdd(&fc_bad, 1ull);
    // find_first / find_last over a strided array: in[i*2] == 1000 at i = 45 and 70
    const uint32_t ff = warp::find_first(in, 100u, [](int x) { return x == 1000; }, 2u);
    const uint32_t fl = warp::find_last(in, 100u, [](int x) { return x == 1000; }, 2u);
    const uint32_t fnone = warp::find_first(in, 100u, [](int x) { return x == -5; }, 2u);
    if (lane == 0) { results[6] = (int)ff; results[7] = (int)fl; results[8] = (int)fnone; }
    // lane0_write publication
    __shared__ int pub;
    warp::lane0_write(&pub, 4242);
    if (pub != 4242) atomicAdd(&fc_bad, 1ull);
}

int test_fc_warp_utils() {
    fc_reset_host();
    const int n = 100000;
    std::vector<int> h(n);
    std::mt19937 rng(7);
    for (auto& x : h) x = (int)(rng() % 1000);
    h[90] = 1000; h[140] = 1000;   // strided index 45 and 70 (stride 2)
    int *d_in, *d_comp, *d_local, *d_res; uint32_t* d_cur;
    cudaMalloc(&d_in, n * sizeof(int)); cudaMalloc(&d_comp, n * sizeof(int)); cudaMalloc(&d_local, 64 * sizeof(int));
    cudaMalloc(&d_res, 16 * sizeof(int)); cudaMalloc(&d_cur, sizeof(uint32_t)); cudaMemset(d_cur, 0, sizeof(uint32_t));
    cudaMemcpy(d_in, h.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    fc_warp_kernel<<<64, 256>>>(d_in, n, d_comp, d_cur, d_local, d_res);
    cudaDeviceSynchronize();
    uint32_t cnt = 0; cudaMemcpy(&cnt, d_cur, sizeof(cnt), cudaMemcpyDeviceToHost);
    std::vector<int> comp(cnt), local(64), res(16);
    cudaMemcpy(comp.data(), d_comp, cnt * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(local.data(), d_local, 64 * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(res.data(), d_res, 16 * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> want_comp; for (int x : h) if (x & 1) want_comp.push_back(x);
    std::vector<int> got_sorted = comp; std::sort(got_sorted.begin(), got_sorted.end());
    std::sort(want_comp.begin(), want_comp.end());
    std::vector<int> want_local; for (int i = 0; i < 64; ++i) if (h[i] % 3 == 0) want_local.push_back(h[i]);
    bool ok = got_sorted == want_comp;
    ok &= res[0] == (int)want_local.size() && std::equal(want_local.begin(), want_local.end(), local.begin());
    ok &= res[1] == 4 && res[2] == 4;     // even lanes 4,14,24 have value 4 -> smallest index 4
    ok &= res[3] == 0 && res[4] == 0;     // even lanes 0,10,20,30 have value 0 -> index 0
    ok &= res[5] == (int)UINT32_MAX;
    ok &= res[6] == 45 && res[7] == 70 && res[8] == 100;
    const auto bad = fc_read(fc_bad);
    printf("warp_utils: compacted=%u (expect %zu) local=%d argmax=(%d,%d) argmin=(%d,%d) find=(%d,%d,%d) bad=%llu\n",
           cnt, want_comp.size(), res[0], res[1], res[2], res[3], res[4], res[6], res[7], res[8], bad);
    cudaFree(d_in); cudaFree(d_comp); cudaFree(d_local); cudaFree(d_res); cudaFree(d_cur);
    return (ok && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// owned_span
// ---------------------------------------------------------------------------
// Slot (cudaMalloc'd by the test) holding the extra reference kept by FcSpanForward.
inline __device__ owned_span<int>* fc_kept_slot = nullptr;

// Tree of "cubes": a node at depth d holds the path of literals from the root;
// each child copies the parent cube and appends one literal. Leaves verify it.
struct FcCubeTree {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, owned_span<int> cube, uint32_t code) {
        atomicAdd(&fc_count, 1ull);
        // cube[i] must be bit i of code (path encoding)
        for (uint32_t i = 0; i < cube.size(); ++i)
            if (cube[i] != (int)((code >> i) & 1u)) atomicAdd(&fc_bad, 1ull);
        if (cube.use_count() != 1u) atomicAdd(&fc_bad, 1ull);
        if (cube.size() < 10) {
            for (uint32_t bit = 0; bit < 2; ++bit) {
                auto child = owned_span<int>::make(cube.size() + 1);
                if (!child) { atomicAdd(&fc_bad, 1ull); continue; }
                for (uint32_t i = 0; i < cube.size(); ++i) child[i] = cube[i];
                child[cube.size()] = (int)bit;
                ctx.spawn(child, code | (bit << cube.size()));
            }
        }
        ctx.kill_task();
        return wrap();
    }
};
static __global__ void fc_make_root(owned_span<int>* out) { *out = owned_span<int>::make(0); }

// Seed keeps an extra reference in a device global and forwards the span to a child.
struct FcSpanForward {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, owned_span<int> s, uint32_t depth) {
        atomicAdd(&fc_count, 1ull);
        if (depth == 0) {
            s[0] = 99;
            s.retain(); *fc_kept_slot = s;    // the global's reference
            s.retain(); ctx.spawn(s, 1u);     // the child's reference
        } else if (s[0] != 99) atomicAdd(&fc_bad, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
static __global__ void fc_make_one(owned_span<int>* out) { *out = owned_span<int>::make(4); }
static __global__ void fc_kept_use(unsigned int* out) { *out = fc_kept_slot->use_count(); fc_kept_slot->release(); }

int test_fc_owned_span() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_reset_host();
    owned_span<int>* d_s; cudaMalloc(&d_s, sizeof(owned_span<int>));
    fc_make_root<<<1, 1>>>(d_s);
    owned_span<int> root; cudaMemcpy(&root, d_s, sizeof(root), cudaMemcpyDeviceToHost);
    auto f = flow(ex).frontier(FcCubeTree{}, FcCap{32}).finalize();
    f.submit(root, (uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto nodes = fc_read(fc_count), bad = fc_read(fc_bad);
    // Forwarding with retain: the global's reference survives the flow.
    fc_reset_host();
    owned_span<int>* d_kept; cudaMalloc(&d_kept, sizeof(owned_span<int>));
    cudaMemcpyToSymbol(fc_kept_slot, &d_kept, sizeof(d_kept));
    fc_make_one<<<1, 1>>>(d_s);
    owned_span<int> one; cudaMemcpy(&one, d_s, sizeof(one), cudaMemcpyDeviceToHost);
    auto g = flow(ex).frontier(FcSpanForward{}, FcCap{4}).finalize();
    g.submit(one, (uint32_t)0);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned int* d_u; cudaMalloc(&d_u, sizeof(unsigned int));
    fc_kept_use<<<1, 1>>>(d_u);
    unsigned int kept = 0; cudaMemcpy(&kept, d_u, sizeof(kept), cudaMemcpyDeviceToHost);
    const auto bad2 = fc_read(fc_bad), n2 = fc_read(fc_count);
    printf("owned_span: tree nodes=%llu (expect 2047) bad=%llu; forward entries=%llu kept_refs=%u (expect 1) bad=%llu\n",
           nodes, bad, n2, kept, bad2);
    cudaFree(d_s); cudaFree(d_u); cudaFree(d_kept);
    FcExecutor::free_on_device(ex);
    return (nodes == 2047 && bad == 0 && n2 == 2 && kept == 1 && bad2 == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// Coroutines in block<N> stages: every macro is team-collective (one
// continuation per task, rank 0's state), and cooperative-groups and light
// teams work between suspensions.
// ---------------------------------------------------------------------------
static void fc_team_reset() { fc_reset_host(); fc_coro_reset<<<1, 1>>>(); cudaDeviceSynchronize(); }
#define FC_TEAM_CHECK_UNIFORM(team, x) do { if ((team).shfl((uint32_t)(x), 0) != (uint32_t)(x)) atomicAdd(&fc_bad, 1ull); } while (0)

// 1. block<32>: phases separated by YIELDs use a cg block team, a cg tile<8>
//    and a light tile<16>. Each entry must run exactly 4 times.
struct FcTeamState : andes::coro_state { uint32_t phase, acc; };
struct FcCoroTeamYield {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamState st) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        if (st.phase == 0xFFFFFFFFu) {
            if (lane == 0) for (int w = 0; w < 64; ++w) ctx.spawn(FcTeamState{});
            ctx.kill_task();
            return wrap();
        }
        if (lane == 0) atomicAdd(&fc_coro_slices, 1ull);
        FC_TEAM_CHECK_UNIFORM(team, st.pc);
        FC_TEAM_CHECK_UNIFORM(team, st.phase);
        ANDES_CORO_BEGIN(st);
            if (lane == 0) atomicAdd(&fc_coro_init, 1ull);
            {   // cg block team: sum of the lane ids
                uint32_t v = lane;
                for (uint32_t o = 16; o; o >>= 1) v += team.shfl_down(v, o);
                v = team.shfl(v, 0);
                if (v != 496) atomicAdd(&fc_bad, 1ull);
                st.acc = v;
            }
            st.phase = 1;
            ANDES_CORO_YIELD(ctx, st);
            if (st.phase != 1 || st.acc != 496) atomicAdd(&fc_bad, 1ull);
            {   // cg tile<8>
                auto tile = ctx.template get_tile_team<8>();
                uint32_t v = 1;
                for (uint32_t o = 4; o; o >>= 1) v += tile.shfl_down(v, o);
                if (tile.shfl(v, 0) != 8 || tile.thread_rank() != lane % 8) atomicAdd(&fc_bad, 1ull);
                tile.sync();
            }
            st.phase = 2;
            ANDES_CORO_YIELD(ctx, st);
            if (st.phase != 2) atomicAdd(&fc_bad, 1ull);
            {   // light tile<16>
                auto lt = ctx.template get_light_tile_team<16>();
                if (lt.thread_rank() != lane % 16 || lt.shfl(lane, 3) != (lane / 16) * 16 + 3) atomicAdd(&fc_bad, 1ull);
                if (lt.shfl_up(lane, 1) != (lane % 16 ? lane - 1 : lane)) atomicAdd(&fc_bad, 1ull);
                lt.sync();
            }
            st.phase = 3;
            ANDES_CORO_YIELD(ctx, st);
            if (st.phase != 3) atomicAdd(&fc_bad, 1ull);
            if (lane == 0) atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_team_yield() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    auto f = flow(ex).frontier(FcCoroTeamYield{}, FcCap{128}).block<32>().finalize();
    FcTeamState seed{}; seed.phase = 0xFFFFFFFFu;
    f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    printf("coro_team_yield: init=%llu done=%llu (expect 64) runs=%llu (expect 256) bad=%llu\n", v[0], v[2], v[3], bad);
    FcExecutor::free_on_device(ex);
    return (v[0] == 64 && v[2] == 64 && v[3] == 256 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 2. block<64> (a multi-warp cg tile): FORK_EACH and FORK alternate for 4
//    levels of 3 branches; the 81 leaves carry distinct base-3 path codes.
struct FcTeamForkState : andes::coro_state { uint32_t level, code; };
struct FcCoroTeamFork {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamForkState st) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        FC_TEAM_CHECK_UNIFORM(team, st.code);
        ANDES_CORO_BEGIN(st);
            while (st.level < 4) {
                if (st.level % 2 == 0) {
                    ANDES_CORO_FORK_EACH(ctx, st, 0b10101u);         // branch = 0, 2, 4
                    st.code = st.code * 3 + st.branch / 2;
                } else {
                    ANDES_CORO_FORK(ctx, st, 3);                     // branch = 0, 1, 2
                    st.code = st.code * 3 + st.branch;
                }
                ++st.level;
            }
            {   // the whole 64-thread team agrees on the leaf (cg multi-warp shfl)
                uint32_t v = (lane == 0) ? st.code : 0u;
                v = team.shfl(v, 0);
                if (v != st.code) atomicAdd(&fc_bad, 1ull);
                team.sync();
            }
            if (lane == 0) { atomicAdd(&fc_count, 1ull); atomicAdd(&fc_aux, (unsigned long long)st.code); }
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_team_fork() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    auto f = flow(ex).frontier(FcCoroTeamFork{}, FcCap{128}).block<64>().finalize();
    f.submit(FcTeamForkState{});
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const auto leaves = fc_read(fc_count), sum = fc_read(fc_aux), bad = fc_read(fc_bad);
    printf("coro_team_fork: leaves=%llu (expect 81) code_sum=%llu (expect 3240) bad=%llu\n", leaves, sum, bad);
    FcExecutor::free_on_device(ex);
    return (leaves == 81 && sum == 3240 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 3. block<32> fork-join: fib(12) via SPAWN / JOIN / RETURN; each leaf's value
//    is a team reduction and every lane sees the same join results.
struct FcTeamFib : andes::coro_state { uint32_t n; andes::coro_join<uint64_t, 2> join; };
struct FcCoroTeamFib {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamFib st) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        if (lane == 0) atomicAdd(&fc_coro_slices, 1ull);
        ANDES_CORO_BEGIN(st);
            if (st.n < 2) {
                uint32_t v = (lane < st.n) ? 1u : 0u;                // team sum = n
                for (uint32_t o = 16; o; o >>= 1) v += team.shfl_down(v, o);
                v = team.shfl(v, 0);
                ANDES_CORO_RETURN(ctx, st, (uint64_t)v);
            }
            { FcTeamFib a{}; a.n = st.n - 1; ANDES_CORO_SPAWN(ctx, st, a); }
            { FcTeamFib b{}; b.n = st.n - 2; ANDES_CORO_SPAWN(ctx, st, b); }
            ANDES_CORO_JOIN(ctx, st);
            {
                auto lt = ctx.template get_light_tile_team<32>();
                if (lt.shfl((uint32_t)st.join.result[0], 0) != (uint32_t)st.join.result[0] ||
                    lt.shfl((uint32_t)st.join.result[1], 0) != (uint32_t)st.join.result[1]) atomicAdd(&fc_bad, 1ull);
            }
            ANDES_CORO_RETURN(ctx, st, st.join.result[0] + st.join.result[1]);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_team_join() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    uint64_t* d_out; cudaMalloc(&d_out, 8); cudaMemset(d_out, 0, 8);
    FcTeamFib root{}; root.n = 12;
    coro_set_root_out(root, d_out);
    auto f = flow(ex).frontier(FcCoroTeamFib{}, FcCap{1024}).block<32>().finalize();
    f.submit(root);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t got = 0; cudaMemcpy(&got, d_out, 8, cudaMemcpyDeviceToHost); cudaFree(d_out);
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    // fib(12) call tree: 465 nodes; the 232 internal ones run twice at most (resumed after the join).
    printf("coro_team_join: fib(12)=%llu (expect 144) runs=%llu (<= 697) bad=%llu\n",
           (unsigned long long)got, v[3], bad);
    FcExecutor::free_on_device(ex);
    return (got == 144 && v[3] >= 465 && v[3] <= 697 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 4. block<32> race + await: 4 children race (child 2 wins at step 5, the
//    rest see coro_lost(ctx, st) and abandon); 16 consumers AWAIT the winner.
inline __device__ andes::coro_promise<uint32_t> fc_team_promise;
static __global__ void fc_team_promise_reset() { fc_team_promise.value = 0; fc_team_promise.is_ready = 0; }
struct FcTeamRace : andes::coro_state { uint32_t role, i; andes::coro_join<uint32_t, 4> join; };
struct FcCoroTeamRace {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamRace st) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        ANDES_CORO_BEGIN(st);
            if (st.role == 0) {                                      // parent
                for (st.i = 0; st.i < 4; ++st.i) { FcTeamRace c{}; c.role = 1; ANDES_CORO_SPAWN_ANY(ctx, st, c); }
                for (st.i = 0; st.i < 16; ++st.i) { FcTeamRace c{}; c.role = 2; if (lane == 0) ctx.spawn(c); }
                ANDES_CORO_JOIN(ctx, st);
                FC_TEAM_CHECK_UNIFORM(team, st.join.winner);
                FC_TEAM_CHECK_UNIFORM(team, st.join.result[0]);
                if (lane == 0) { fc_team_promise.set(st.join.winner * 1000 + st.join.result[0]); }
            } else if (st.role == 1) {                               // racing child
                for (st.i = 0; st.i < 50; ++st.i) {
                    if (andes::coro_lost(ctx, st)) {
                        if (lane == 0) atomicAdd(&fc_aux, 1ull);
                        ANDES_CORO_ABANDON(ctx, st);
                    }
                    if (st.join.slot == 2 && st.i == 5) ANDES_CORO_RETURN(ctx, st, 77u);
                    ANDES_CORO_YIELD(ctx, st);
                }
                ANDES_CORO_ABANDON(ctx, st);
            } else {                                                 // consumer
                ANDES_CORO_AWAIT(ctx, st, fc_team_promise.ready());
                if (fc_team_promise.get() != 2077u) atomicAdd(&fc_bad, 1ull);
                if (lane == 0) atomicAdd(&fc_count, 1ull);
            }
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_team_race_await() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset(); fc_team_promise_reset<<<1, 1>>>(); cudaDeviceSynchronize();
    auto f = flow(ex).frontier(FcCoroTeamRace{}, FcCap{128}).block<32>().finalize();
    f.submit(FcTeamRace{});
    ex->launch_tasks();
    cudaDeviceSynchronize();
    andes::coro_promise<uint32_t> p{};
    cudaMemcpyFromSymbol(&p, fc_team_promise, sizeof(p));
    const auto consumers = fc_read(fc_count), lost = fc_read(fc_aux), bad = fc_read(fc_bad);
    printf("coro_team_race_await: promise=%u (expect 2077) consumers=%llu (expect 16) losers=%llu (<= 3) bad=%llu\n",
           p.value, consumers, lost, bad);
    FcExecutor::free_on_device(ex);
    return (p.is_ready && p.value == 2077u && consumers == 16 && lost <= 3 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 5. Light whole-block team: block<256> (= the executor block size), a sync +
//    shared broadcast every slice, 32 entries x 6 runs.
struct FcTeamLoop : andes::coro_state { uint32_t i, seed; };
struct FcCoroFullBlock {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamLoop st) {
        auto team = ctx.template get_full_block_team<256>();
        const uint32_t lane = team.thread_rank();
        if (st.seed == 0xFFFFFFFFu) {
            if (lane == 0) for (uint32_t w = 0; w < 32; ++w) { FcTeamLoop c{}; c.seed = w; ctx.spawn(c); }
            ctx.kill_task();
            return wrap();
        }
        if (lane == 0) atomicAdd(&fc_coro_slices, 1ull);
        ANDES_CORO_BEGIN(st);
            for (st.i = 0; st.i < 5; ++st.i) {
                if (team.shfl(st.seed * 100 + st.i + (lane == 7 ? 0u : 1000000u), 7) != st.seed * 100 + st.i)
                    atomicAdd(&fc_bad, 1ull);
                team.sync();
                ANDES_CORO_YIELD(ctx, st);
            }
            if (lane == 0) atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_full_block_team() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    auto f = flow(ex).frontier(FcCoroFullBlock{}, FcCap{128}).block<256>().finalize();
    FcTeamLoop seed{}; seed.seed = 0xFFFFFFFFu;
    f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    printf("coro_full_block_team: done=%llu (expect 32) runs=%llu (expect 192) bad=%llu\n", v[2], v[3], bad);
    FcExecutor::free_on_device(ex);
    return (v[2] == 32 && v[3] == 192 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 6. A stop with checkpointing in a block<32> frontier: every entry is saved
//    exactly once (YIELD_OR_SAVE mid-run, SAVE_IF_STOPPING in the drain round).
struct FcCoroTeamCkpt {
    andes::coro_checkpoint<FcTeamLoop>* ck;
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, FcTeamLoop st) {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        if (st.seed == 0xFFFFFFFFu) {
            if (lane == 0) for (uint32_t w = 0; w < 64; ++w) { FcTeamLoop c{}; c.seed = w; ctx.spawn(c); }
            ctx.kill_task();
            return wrap();
        }
        ANDES_CORO_SAVE_IF_STOPPING(ctx, st, ck);
        if (lane == 0 && atomicAdd(&fc_coro_slices, 1ull) + 1 == 300) ctx.request_stop();
        ANDES_CORO_BEGIN(st);
            for (st.i = 0; st.i < 1000000; ++st.i) {
                fc_spin_ns(200);
                ANDES_CORO_YIELD_OR_SAVE(ctx, st, ck);
            }
            if (lane == 0) atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap();
    }
};

int test_fc_coro_team_checkpoint() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    auto* ck = andes::coro_checkpoint<FcTeamLoop>::create(4096);
    auto src = stop_source::create();
    auto f = flow(ex).frontier(FcCoroTeamCkpt{ck}, FcCap{128}).block<32>().finalize();
    f.set_stop_token(src);
    FcTeamLoop seed{}; seed.seed = 0xFFFFFFFFu;
    f.submit(seed);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    uint32_t lost = 0;
    const uint32_t saved = andes::coro_checkpoint<FcTeamLoop>::saved(ck, &lost);
    std::vector<FcTeamLoop> h(saved);
    andes::coro_checkpoint<FcTeamLoop> hc{};
    cudaMemcpy(&hc, ck, sizeof(hc), cudaMemcpyDeviceToHost);
    cudaMemcpy(h.data(), hc.data, saved * sizeof(FcTeamLoop), cudaMemcpyDeviceToHost);
    std::vector<int> seen(64, 0);
    bool ok_ids = true;
    for (auto& s : h) { if (s.seed < 64) ++seen[s.seed]; else ok_ids = false; }
    for (int c : seen) if (c != 1) ok_ids = false;
    unsigned long long v[4]; fc_coro_read(v);
    printf("coro_team_checkpoint: saved=%u (expect 64, each entry once: %s) lost=%u done=%llu (expect 0)\n",
           saved, ok_ids ? "yes" : "no", lost, v[2]);
    andes::coro_checkpoint<FcTeamLoop>::destroy(ck);
    src.destroy();
    FcExecutor::free_on_device(ex);
    return (saved == 64 && ok_ids && lost == 0 && v[2] == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// 7. recurse .block<32>(): FORK_AS into 4 branches, each YIELD_AS twice
//    (cg tile<4> and light tile<8> work between), then rank 0 contributes 1.
struct FcTeamRec : andes::coro_state { uint32_t step, root; };
struct FcCoroTeamRec {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcTeamRec st) const {
        const uint32_t lane = ctx.get_block_rank();
        if (lane == 0) atomicAdd(&fc_coro_slices, 1ull);
        ANDES_CORO_BEGIN(st);
            ANDES_CORO_FORK_AS(ctx, st, 4, FcCoroTeamRec);
            for (st.step = 0; st.step < 2; ++st.step) {
                {
                    auto tile = ctx.template get_tile_team<4>();
                    uint32_t v = 1;
                    for (uint32_t o = 2; o; o >>= 1) v += tile.shfl_down(v, o);
                    if (tile.shfl(v, 0) != 4) atomicAdd(&fc_bad, 1ull);
                    auto lt = ctx.template get_light_tile_team<8>();
                    if (lt.shfl(lane, 0) != (lane / 8) * 8) atomicAdd(&fc_bad, 1ull);
                }
                ANDES_CORO_YIELD_AS(ctx, st, FcCoroTeamRec{}, st);
            }
            if (lane == 0) atomicAdd(&fc_coro_done, 1ull);
        ANDES_CORO_END();
        if (lane != 0) ctx.kill_task();
        return wrap((uint64_t)1);
    }
};

int test_fc_coro_team_recurse() {
    fc_ensure_allocator();
    auto* ex = fc_make_executor();
    fc_team_reset();
    auto f = flow(ex).recurse(FcCoroTeamRec{}).block<32>().reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    auto h = f.submit(FcTeamRec{});
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const uint64_t total = h.get();
    unsigned long long v[4]; fc_coro_read(v);
    const auto bad = fc_read(fc_bad);
    printf("coro_team_recurse: reduced=%llu (expect 4) done=%llu (expect 4) runs=%llu (expect 13) bad=%llu\n",
           (unsigned long long)total, v[2], v[3], bad);
    FcExecutor::free_on_device(ex);
    return (total == 4 && v[2] == 4 && v[3] == 13 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ---------------------------------------------------------------------------
// The full coroutine macro set in recurse (re-enqueue = the running functor as
// a subtask via ctx.respawn / ctx.yield_self), with and without .saturate()
// folding (folded subtrees run the coroutine inline).
// ---------------------------------------------------------------------------
// 8-queens with plain YIELD, FORK_EACH and FORK; each solution contributes 1.
struct FcRecQ : andes::coro_state { uint32_t row, cols, d1, d2; };
struct FcCoroRecQueens {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcRecQ st) const {
        ANDES_CORO_BEGIN(st);
            ANDES_CORO_YIELD(ctx, st);                                  // resume once before searching
            while (st.row < 8) {
                if (st.row == 0) {
                    ANDES_CORO_FORK(ctx, st, 8);                        // column = branch
                } else {
                    ANDES_CORO_FORK_EACH(ctx, st, ~(st.cols | st.d1 | st.d2) & 0xFFu);
                }
                {
                    const uint32_t bit = 1u << st.branch;
                    if ((st.cols | st.d1 | st.d2) & bit) { ctx.kill_task(); return wrap((uint64_t)0); }
                    st.cols |= bit; st.d1 = (st.d1 | bit) << 1; st.d2 = (st.d2 | bit) >> 1; ++st.row;
                }
            }
            return wrap((uint64_t)1);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

template <bool Sat>
static uint64_t fc_run_rec_queens() {
    auto* ex = fc_make_executor();
    uint64_t total = 0;
    if constexpr (Sat) {
        auto f = flow(ex).recurse(FcCoroRecQueens{}).template saturate<64>().reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(FcRecQ{}); ex->launch_tasks(); cudaDeviceSynchronize(); total = h.get();
    } else {
        auto f = flow(ex).recurse(FcCoroRecQueens{}).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(FcRecQ{}); ex->launch_tasks(); cudaDeviceSynchronize(); total = h.get();
    }
    FcExecutor::free_on_device(ex);
    return total;
}

int test_fc_coro_recurse_fork() {
    fc_ensure_allocator();
    fc_team_reset();
    const uint64_t a = fc_run_rec_queens<false>(), b = fc_run_rec_queens<true>();
    printf("coro_recurse_fork: 8-queens=%llu, with saturate<64> fold=%llu (expect 92)\n",
           (unsigned long long)a, (unsigned long long)b);
    return (a == 92 && b == 92) ? TEST_SUCCESS : TEST_FAILURE;
}

// fib(15) fork-join in recurse: SPAWN / JOIN / RETURN to the root out pointer;
// the leaves also contribute 1 each to a downstream sum (fib(16) = 987 leaves).
struct FcRecFib : andes::coro_state { uint32_t n; andes::coro_join<uint64_t, 2> join; };
struct FcCoroRecFib {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcRecFib st) const {
        ANDES_CORO_BEGIN(st);
            if (st.n < 2) {
                ::andes::coro_detail::deliver(ctx, st, (uint64_t)st.n);   // result to the parent ...
                return wrap((uint64_t)1);                                // ... and 1 to the reduce
            }
            { FcRecFib a{}; a.n = st.n - 1; ANDES_CORO_SPAWN(ctx, st, a); }
            { FcRecFib b{}; b.n = st.n - 2; ANDES_CORO_SPAWN(ctx, st, b); }
            ANDES_CORO_JOIN(ctx, st);
            ANDES_CORO_RETURN(ctx, st, st.join.result[0] + st.join.result[1]);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

template <bool Sat>
static void fc_run_rec_fib(uint64_t& fib, uint64_t& leaves) {
    auto* ex = fc_make_executor();
    uint64_t* d_out; cudaMalloc(&d_out, 8); cudaMemset(d_out, 0, 8);
    FcRecFib root{}; root.n = 15;
    coro_set_root_out(root, d_out);
    if constexpr (Sat) {
        auto f = flow(ex).recurse(FcCoroRecFib{}).template saturate<32>().reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(root); ex->launch_tasks(); cudaDeviceSynchronize(); leaves = h.get();
    } else {
        auto f = flow(ex).recurse(FcCoroRecFib{}).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(root); ex->launch_tasks(); cudaDeviceSynchronize(); leaves = h.get();
    }
    cudaMemcpy(&fib, d_out, 8, cudaMemcpyDeviceToHost); cudaFree(d_out);
    FcExecutor::free_on_device(ex);
}

int test_fc_coro_recurse_join() {
    fc_ensure_allocator();
    fc_team_reset();
    uint64_t f0 = 0, l0 = 0, f1 = 0, l1 = 0;
    fc_run_rec_fib<false>(f0, l0);
    fc_run_rec_fib<true>(f1, l1);
    printf("coro_recurse_join: fib(15)=%llu leaves=%llu; saturate<32> fold: fib=%llu leaves=%llu (expect 610 / 987)\n",
           (unsigned long long)f0, (unsigned long long)l0, (unsigned long long)f1, (unsigned long long)l1);
    return (f0 == 610 && l0 == 987 && f1 == 610 && l1 == 987) ? TEST_SUCCESS : TEST_FAILURE;
}

// AWAIT and checkpointing in recurse: 8 consumers await a producer's value;
// then 64 chains are stopped mid-run and each is saved exactly once.
inline __device__ andes::coro_promise<uint32_t> fc_rec_promise;
static __global__ void fc_rec_promise_reset() { fc_rec_promise.value = 0; fc_rec_promise.is_ready = 0; }
struct FcRecAw : andes::coro_state { uint32_t role, i; };
struct FcCoroRecAwait {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcRecAw st) const {
        ANDES_CORO_BEGIN(st);
            if (st.role == 0) {                                          // root: 1 producer + 8 consumers
                for (st.i = 0; st.i < 9; ++st.i) { FcRecAw c{}; c.role = st.i == 0 ? 1 : 2; ctx.subtask(FcCoroRecAwait{}, c); }
                ctx.kill_task();
                return wrap((uint64_t)0);
            }
            if (st.role == 1) {                                          // producer: 20 slices, then publish
                for (st.i = 0; st.i < 20; ++st.i) ANDES_CORO_YIELD(ctx, st);
                fc_rec_promise.set(4242u);
                ctx.kill_task();
                return wrap((uint64_t)0);
            }
            ANDES_CORO_AWAIT(ctx, st, fc_rec_promise.ready());
            if (fc_rec_promise.get() != 4242u) atomicAdd(&fc_bad, 1ull);
            return wrap((uint64_t)1);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};
struct FcCoroRecCkpt {
    andes::coro_checkpoint<FcRecAw>* ck;
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcRecAw st) const {
        if (st.role == 0) {
            for (uint32_t c = 0; c < 64; ++c) { FcRecAw w{}; w.role = 1; w.i = c; ctx.subtask(*this, w); }
            ctx.kill_task();
            return wrap((uint64_t)0);
        }
        ANDES_CORO_SAVE_IF_STOPPING(ctx, st, ck);
        if (atomicAdd(&fc_coro_slices, 1ull) + 1 == 300) ctx.request_stop();
        ANDES_CORO_BEGIN(st);
            for (;;) {
                fc_spin_ns(200);
                ANDES_CORO_YIELD_OR_SAVE(ctx, st, ck);
            }
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

int test_fc_coro_recurse_await_checkpoint() {
    fc_ensure_allocator();
    fc_team_reset(); fc_rec_promise_reset<<<1, 1>>>(); cudaDeviceSynchronize();
    uint64_t consumers = 0;
    {
        auto* ex = fc_make_executor();
        auto f = flow(ex).recurse(FcCoroRecAwait{}).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(FcRecAw{}); ex->launch_tasks(); cudaDeviceSynchronize(); consumers = h.get();
        FcExecutor::free_on_device(ex);
    }
    auto* ck = andes::coro_checkpoint<FcRecAw>::create(4096);
    uint32_t saved = 0, lost = 0; bool once = true;
    {
        auto* ex = fc_make_executor();
        auto src = stop_source::create();
        auto f = flow(ex).recurse(FcCoroRecCkpt{ck}).reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
        f.set_stop_token(src);
        auto h = f.submit(FcRecAw{}); ex->launch_tasks(); cudaDeviceSynchronize(); (void)h;
        saved = andes::coro_checkpoint<FcRecAw>::saved(ck, &lost);
        andes::coro_checkpoint<FcRecAw> hc{};
        cudaMemcpy(&hc, ck, sizeof(hc), cudaMemcpyDeviceToHost);
        std::vector<FcRecAw> hs(saved);
        cudaMemcpy(hs.data(), hc.data, saved * sizeof(FcRecAw), cudaMemcpyDeviceToHost);
        std::vector<int> seen(64, 0);
        for (auto& s : hs) { if (s.i < 64) ++seen[s.i]; else once = false; }
        for (int c : seen) if (c != 1) once = false;
        src.destroy();
        FcExecutor::free_on_device(ex);
    }
    andes::coro_checkpoint<FcRecAw>::destroy(ck);
    const auto bad = fc_read(fc_bad);
    printf("coro_recurse_await_checkpoint: consumers=%llu (expect 8) saved=%u (expect 64, each once: %s) lost=%u bad=%llu\n",
           (unsigned long long)consumers, saved, once ? "yes" : "no", lost, bad);
    return (consumers == 8 && saved == 64 && once && lost == 0 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// block<32> recurse fork-join: fib(10) via SPAWN / JOIN / RETURN with team work.
struct FcCoroRecTeamFib {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, FcRecFib st) const {
        auto team = ctx.get_block_team();
        const uint32_t lane = team.thread_rank();
        ANDES_CORO_BEGIN(st);
            if (st.n < 2) {
                uint32_t v = (lane < st.n) ? 1u : 0u;
                for (uint32_t o = 16; o; o >>= 1) v += team.shfl_down(v, o);
                ANDES_CORO_RETURN(ctx, st, (uint64_t)team.shfl(v, 0));
            }
            { FcRecFib a{}; a.n = st.n - 1; ANDES_CORO_SPAWN(ctx, st, a); }
            { FcRecFib b{}; b.n = st.n - 2; ANDES_CORO_SPAWN(ctx, st, b); }
            ANDES_CORO_JOIN(ctx, st);
            FC_TEAM_CHECK_UNIFORM(team, st.join.result[0]);
            ANDES_CORO_RETURN(ctx, st, st.join.result[0] + st.join.result[1]);
        ANDES_CORO_END();
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

int test_fc_coro_recurse_team_join() {
    fc_ensure_allocator();
    fc_team_reset();
    auto* ex = fc_make_executor();
    uint64_t* d_out; cudaMalloc(&d_out, 8); cudaMemset(d_out, 0, 8);
    FcRecFib root{}; root.n = 10;
    coro_set_root_out(root, d_out);
    auto f = flow(ex).recurse(FcCoroRecTeamFib{}).block<32>().reduce(andes::sum_reducer<uint64_t>()).finalize_with_result();
    auto h = f.submit(root); ex->launch_tasks(); cudaDeviceSynchronize();
    const uint64_t contrib = h.get();
    uint64_t got = 0; cudaMemcpy(&got, d_out, 8, cudaMemcpyDeviceToHost); cudaFree(d_out);
    const auto bad = fc_read(fc_bad);
    printf("coro_recurse_team_join: fib(10)=%llu (expect 55) reduce=%llu (expect 0) bad=%llu\n",
           (unsigned long long)got, (unsigned long long)contrib, bad);
    FcExecutor::free_on_device(ex);
    return (got == 55 && contrib == 0 && bad == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// Folding respects kill_task: internal nodes spawn their children and kill
// themselves (returning 0), leaves return 100 + depth. min over the tree must
// be a leaf value with and without a fold.
struct FcKillTree {
    template <typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth) const {
        if (depth == 10) return wrap((uint64_t)(100 + depth));
        ctx.subtask(FcKillTree{}, depth + 1);
        ctx.subtask(FcKillTree{}, depth + 1);
        ctx.kill_task();
        return wrap((uint64_t)0);
    }
};

int test_fc_fold_respects_kill() {
    fc_ensure_allocator();
    uint64_t a = 0, b = 0;
    {
        auto* ex = fc_make_executor();
        auto f = flow(ex).recurse(FcKillTree{}).reduce(andes::min_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(0u); ex->launch_tasks(); cudaDeviceSynchronize(); a = h.get();
        FcExecutor::free_on_device(ex);
    }
    {
        auto* ex = fc_make_executor();
        auto f = flow(ex).recurse(FcKillTree{}).template saturate<16>().reduce(andes::min_reducer<uint64_t>()).finalize_with_result();
        auto h = f.submit(0u); ex->launch_tasks(); cudaDeviceSynchronize(); b = h.get();
        FcExecutor::free_on_device(ex);
    }
    printf("fold_respects_kill: min=%llu, with saturate<16> fold=%llu (expect 110)\n",
           (unsigned long long)a, (unsigned long long)b);
    return (a == 110 && b == 110) ? TEST_SUCCESS : TEST_FAILURE;
}
