#include "saturate_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_saturate() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        // Device-side recursion through process_tasks_kernel's vtable can't be
        // statically bounded; reserve generous per-thread stack (matches the
        // deterministic_reduce recurse tests this is modeled on).
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        initialized = true;
    }
}

// Binary recurse tree: each internal node spawns two children and contributes
// the reducer identity (0); each leaf contributes 1. Sum over the tree = number
// of leaves = 2^D. Kept at TU scope (not an anonymous namespace) to avoid the
// cudafe1 stub-generator issues heavy templated functors hit in anon namespaces.
struct LeafCountTreeRecurse {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint64_t depth) const {
        if (depth > 0) {
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            ctx.subtask(LeafCountTreeRecurse{}, depth - 1);
            return 0ull;  // internal nodes contribute identity
        }
        return 1ull;      // leaf contributes 1
    }
};

// Depth chosen so the live frontier (2^k at level k) comfortably exceeds every
// saturation width under test (8/64/512), guaranteeing the fold path fires.
static constexpr uint64_t kDepth = 12;
static constexpr uint64_t kExpected = 1ull << kDepth;  // 4096 leaves

// Saturated variant: .saturate<W>() is chained onto the recurse holder (the
// last holder at that point), before the reduce that provides the fold reducer.
template<uint32_t W>
static int run_saturate_case(uint64_t expected) {
    ensure_allocator_saturate();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 20, /*tasks_per_queue*/ 1 << 15,
        /*blocks_in_pool*/ 2048, /*slots_per_block*/ 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .template saturate<W>()
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(kDepth);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != expected) {
        fprintf(stderr, "[saturate<%u>] got %llu, expected %llu\n",
                W, (unsigned long long)value, (unsigned long long)expected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_saturate_baseline() {
    ensure_allocator_saturate();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 1 << 15, 2048, 256);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .recurse(LeafCountTreeRecurse{})
        .deterministic_reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(kDepth);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    TestExecutor::free_on_device(executor);

    if (value != kExpected) {
        fprintf(stderr, "[saturate baseline] got %llu, expected %llu\n",
                (unsigned long long)value, (unsigned long long)kExpected);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_saturate_w8()   { return run_saturate_case<8>(kExpected); }
int test_saturate_w64()  { return run_saturate_case<64>(kExpected); }
int test_saturate_w512() { return run_saturate_case<512>(kExpected); }

// ───────────────────────────────────────────────────────────────────────────
// recurse -> close coarsening (no reducer). Leaves' results are not consumed;
// the work is side effects. Folding must keep: every node body runs exactly
// once, the close fires iff some node arrives (was not killed), it forwards a
// valid arriving node's args, and the flow's later stages run once.
// ───────────────────────────────────────────────────────────────────────────

__device__ unsigned long long sc_nodes = 0;    // node bodies run
__device__ unsigned long long sc_leaves = 0;   // leaf bodies run
__device__ unsigned long long sc_folded = 0;   // node bodies run under a fold ctx
__device__ unsigned long long sc_fired = 0;    // post-close stage executions

static void sc_reset() {
    const unsigned long long z = 0;
    cudaMemcpyToSymbol(sc_nodes, &z, sizeof(z));
    cudaMemcpyToSymbol(sc_leaves, &z, sizeof(z));
    cudaMemcpyToSymbol(sc_folded, &z, sizeof(z));
    cudaMemcpyToSymbol(sc_fired, &z, sizeof(z));
    cudaDeviceSynchronize();
}
static unsigned long long sc_read(const unsigned long long& sym) {
    unsigned long long v = 0;
    cudaMemcpyFromSymbol(&v, sym, sizeof(v));
    return v;
}
struct ScCounts { unsigned long long nodes, leaves, folded, fired; };
static ScCounts sc_counts() {
    cudaDeviceSynchronize();
    return {sc_read(sc_nodes), sc_read(sc_leaves), sc_read(sc_folded), sc_read(sc_fired)};
}

template<typename Ctx>
__device__ void sc_note_node() {
    atomicAdd(&sc_nodes, 1ull);
    if constexpr (andes::is_fold_ctx_v<Ctx>) atomicAdd(&sc_folded, 1ull);
}

using ScExecutor = andes::Executor<andes::GpuTaskBase*>;
static ScExecutor* sc_make_executor() {
    ensure_allocator_saturate();
    return ScExecutor::generate_on_device(32, 1'000'000, 100'000ULL, 1024);
}

static constexpr uint32_t kFan = 4;
static constexpr unsigned long long sc_pow(unsigned long long b, uint32_t e) {
    unsigned long long r = 1; for (uint32_t i = 0; i < e; ++i) r *= b; return r;
}
static constexpr unsigned long long sc_tree_nodes(uint32_t d) {   // (4^(d+1)-1)/3
    return (sc_pow(kFan, d + 1) - 1) / (kFan - 1);
}

// Madison shape: every node kills itself; the work is the counters.
struct ScKillTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        sc_note_node<Ctx>();
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.subtask(ScKillTree{}, depth - 1);
        ctx.kill_task();
        return wrap();
    }
};

// Nodes are not killed (every node arrives at the close).
struct ScLiveTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        sc_note_node<Ctx>();
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.subtask(ScLiveTree{}, depth - 1);
        return wrap();
    }
};

// Internal nodes killed; a leaf arrives iff (id % Mod) == Hit, carrying its id.
// Mod == 0: no node arrives at all.
template<uint32_t Mod, uint32_t Hit>
struct ScTagTree {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint32_t depth, uint64_t id) const {
        sc_note_node<Ctx>();
        if (depth > 0) {
            for (uint32_t k = 0; k < kFan; ++k) ctx.subtask(ScTagTree{}, depth - 1, id * kFan + k);
            ctx.kill_task();
        } else {
            atomicAdd(&sc_leaves, 1ull);
            if (Mod == 0 || (id % Mod) != Hit) ctx.kill_task();
        }
        return wrap(id);
    }
};

struct ScAfterClose {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t tag) const {
        atomicAdd(&sc_fired, 1ull);
        return wrap(tag);
    }
};

// Linear chain (fan-out 1): deep recursion folds without device-stack growth.
struct ScChain {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n) const {
        sc_note_node<Ctx>();
        if (n > 0) ctx.subtask(ScChain{}, n - 1);
        else atomicAdd(&sc_leaves, 1ull);
        ctx.kill_task();
        return wrap();
    }
};

// Alternating functor types: a child of a different type is never stacked
// (it is spawned), and still folds once it runs as a task of its own.
struct ScTreeB;
struct ScTreeA {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const;
};
struct ScTreeB {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        sc_note_node<Ctx>();
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else { ctx.subtask(ScTreeA{}, depth - 1); ctx.subtask(ScTreeB{}, depth - 1);
               ctx.subtask(ScTreeA{}, depth - 1); ctx.subtask(ScTreeB{}, depth - 1); }
        ctx.kill_task();
        return wrap();
    }
};
template<typename Ctx>
__device__ CudaTuple<> ScTreeA::operator()(Ctx& ctx, uint32_t depth) const {
    sc_note_node<Ctx>();
    if (depth == 0) atomicAdd(&sc_leaves, 1ull);
    else { ctx.subtask(ScTreeA{}, depth - 1); ctx.subtask(ScTreeB{}, depth - 1);
           ctx.subtask(ScTreeA{}, depth - 1); ctx.subtask(ScTreeB{}, depth - 1); }
    ctx.kill_task();
    return wrap();
}

// Every node first yields itself once (phase 0 -> 1), then expands.
struct ScYieldTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth, uint32_t phase) const {
        if (phase == 0) { ctx.yield(ScYieldTree{}, depth, 1u); return wrap(); }
        sc_note_node<Ctx>();
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.subtask(ScYieldTree{}, depth - 1, 0u);
        ctx.kill_task();
        return wrap();
    }
};

// Requests a stop once StopAt node bodies have run.
template<unsigned long long StopAt>
struct ScStopTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        const unsigned long long c = atomicAdd(&sc_nodes, 1ull) + 1;
        if constexpr (andes::is_fold_ctx_v<Ctx>) atomicAdd(&sc_folded, 1ull);
        if (c == StopAt) ctx.request_stop();
        if (ctx.stop_requested()) { ctx.kill_task(); return wrap(); }
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.subtask(ScStopTree{}, depth - 1);
        ctx.kill_task();
        return wrap();
    }
};

static int sc_check(const char* name, ScCounts c, unsigned long long nodes, unsigned long long leaves,
                    bool expect_fold) {
    const bool ok = c.nodes == nodes && c.leaves == leaves && (!expect_fold || c.folded > 0);
    printf("[%s] nodes=%llu/%llu leaves=%llu/%llu folded=%llu fired=%llu %s\n", name,
           c.nodes, nodes, c.leaves, leaves, c.folded, c.fired, ok ? "OK" : "FAIL");
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}

// W == 0: no .saturate; W == ~0u: .saturate() (auto knee); else .saturate<W>().
template<uint32_t W, typename Flow>
static auto sc_saturate(Flow f) {
    if constexpr (W == 0u) return f;
    else if constexpr (W == 0xFFFFFFFFu) return f.saturate();
    else return f.template saturate<W>();
}

template<uint32_t W>
static int sc_kill_tree_case(const char* name, uint32_t depth, bool expect_fold) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto f = sc_saturate<W>(flow(ex).recurse(ScKillTree{})).close().finalize();
    f.submit(depth);
    ex->launch_tasks();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    return sc_check(name, c, sc_tree_nodes(depth), sc_pow(kFan, depth), expect_fold);
}

int test_saturate_close_baseline() { return sc_kill_tree_case<0>("close baseline", 8, false); }
int test_saturate_close_w1()       { return sc_kill_tree_case<1>("close w1", 8, true); }
int test_saturate_close_w8()       { return sc_kill_tree_case<8>("close w8", 8, true); }
int test_saturate_close_w64()      { return sc_kill_tree_case<64>("close w64", 8, true); }
int test_saturate_close_w1024()    { return sc_kill_tree_case<1024>("close w1024", 8, true); }
// Auto knee: needs a frontier of ~one GPU wave; the fold may or may not latch on
// a given GPU, so only the side effects are checked.
int test_saturate_close_auto()     { return sc_kill_tree_case<0xFFFFFFFFu>("close auto", 10, false); }

struct ScAfterClose0 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&) const {
        atomicAdd(&sc_fired, 1ull);
        return wrap((uint64_t)42);
    }
};

// Every node arrives (none killed) / every leaf arrives (internal nodes killed);
// the close fires once and the stage after it runs exactly once.
template<uint32_t W>
static int sc_live_case(const char* name) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    int rc = TEST_SUCCESS;
    {
        sc_reset();
        auto fin = sc_saturate<W>(flow(ex).recurse(ScLiveTree{})).close().transform(ScAfterClose0{}).finalize_with_result();
        auto h = fin.submit((uint32_t)7);
        ex->launch_tasks();
        const uint64_t v = h.get();
        const auto c = sc_counts();
        rc |= sc_check(name, c, sc_tree_nodes(7), sc_pow(kFan, 7), W != 0);
        if (c.fired != 1 || v != 42) { printf("  live: fired=%llu v=%llu FAIL\n", c.fired, (unsigned long long)v); rc = TEST_FAILURE; }
    }
    {
        sc_reset();
        auto fin = sc_saturate<W>(flow(ex).recurse(ScTagTree<1, 0>{})).close().transform(ScAfterClose{}).finalize_with_result();
        auto h = fin.submit((uint32_t)7, (uint64_t)0);
        ex->launch_tasks();
        const uint64_t tag = h.get();
        const auto c = sc_counts();
        rc |= sc_check(name, c, sc_tree_nodes(7), sc_pow(kFan, 7), W != 0);
        if (c.fired != 1 || tag >= sc_pow(kFan, 7)) { printf("  leaves: fired=%llu tag=%llu FAIL\n", c.fired, (unsigned long long)tag); rc = TEST_FAILURE; }
    }
    ScExecutor::free_on_device(ex);
    return rc;
}
int test_saturate_close_live_then_stage() {
    return sc_live_case<0>("close live+stage baseline") | sc_live_case<16>("close live+stage w16") |
           sc_live_case<1>("close live+stage w1");
}

// Kill-heavy: internal nodes always killed, only 1 leaf in 7 arrives; the close
// must fire once with a VALID arriving leaf's id (id % 7 == 3).
template<uint32_t W>
static int sc_sparse_arrival_case(const char* name) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto fin = sc_saturate<W>(flow(ex).recurse(ScTagTree<7, 3>{})).close().transform(ScAfterClose{}).finalize_with_result();
    auto h = fin.submit((uint32_t)8, (uint64_t)0);
    ex->launch_tasks();
    const uint64_t tag = h.get();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    int rc = sc_check(name, c, sc_tree_nodes(8), sc_pow(kFan, 8), W != 0);
    if (c.fired != 1 || (tag % 7) != 3 || tag >= sc_pow(kFan, 8)) {
        printf("  fired=%llu tag=%llu (want fired=1, tag%%7==3) FAIL\n", c.fired, (unsigned long long)tag);
        rc = TEST_FAILURE;
    }
    return rc;
}
int test_saturate_close_sparse_arrival() {
    int rc = sc_sparse_arrival_case<0>("close sparse baseline");
    rc |= sc_sparse_arrival_case<1>("close sparse w1");
    rc |= sc_sparse_arrival_case<64>("close sparse w64");
    return rc;
}

// No node arrives: the close never fires (in both modes), the flow still ends.
template<uint32_t W>
static int sc_no_arrival_case(const char* name) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto fin = sc_saturate<W>(flow(ex).recurse(ScTagTree<0, 0>{})).close().transform(ScAfterClose{}).finalize();
    fin.submit((uint32_t)6, (uint64_t)0);
    ex->launch_tasks();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    int rc = sc_check(name, c, sc_tree_nodes(6), sc_pow(kFan, 6), W != 0);
    if (c.fired != 0) { printf("  fired=%llu (want 0) FAIL\n", c.fired); rc = TEST_FAILURE; }
    return rc;
}
int test_saturate_close_no_arrival() {
    return sc_no_arrival_case<0>("close none baseline") | sc_no_arrival_case<8>("close none w8");
}

// 100k-deep chain under .saturate<1>(): folded iteratively in one task.
int test_saturate_close_deep_chain() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto f = flow(ex).recurse(ScChain{}).template saturate<1>().close().finalize();
    f.submit((uint32_t)100000);
    ex->launch_tasks();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    return sc_check("close deep chain w1", c, 100001ull, 1ull, true);
}

// Mixed functor types (spawned, not stacked) and for_each-seeded roots.
int test_saturate_close_mixed_types() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto f = flow(ex).recurse(ScTreeA{}).template saturate<8>().close().finalize();
    f.submit((uint32_t)7);
    ex->launch_tasks();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    return sc_check("close mixed types w8", c, sc_tree_nodes(7), sc_pow(kFan, 7), false);
}

struct ScSeed {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t n) const { return DIMS<1>(n); }
};
struct ScSeedDepth {
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx&, uint32_t) const { return wrap((uint32_t)5); }
};
int test_saturate_close_for_each_roots() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sc_reset();
    auto f = flow(ex).for_each(ScSeed{}).transform(ScSeedDepth{})
                     .recurse(ScKillTree{}).template saturate<64>().close().finalize();
    f.submit((uint32_t)100);
    ex->launch_tasks();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    return sc_check("close for_each roots w64", c, 100ull * sc_tree_nodes(5), 100ull * sc_pow(kFan, 5), true);
}

// ctx.yield inside a folded subtree continues inline.
int test_saturate_close_yield() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    int rc = TEST_SUCCESS;
    for (int v = 0; v < 2; ++v) {
        sc_reset();
        if (v == 0) {
            auto f = flow(ex).recurse(ScYieldTree{}).close().finalize();
            f.submit((uint32_t)6, 0u);
            ex->launch_tasks();
            rc |= sc_check("close yield baseline", sc_counts(), sc_tree_nodes(6), sc_pow(kFan, 6), false);
        } else {
            auto f = flow(ex).recurse(ScYieldTree{}).template saturate<8>().close().finalize();
            f.submit((uint32_t)6, 0u);
            ex->launch_tasks();
            rc |= sc_check("close yield w8", sc_counts(), sc_tree_nodes(6), sc_pow(kFan, 6), true);
        }
    }
    ScExecutor::free_on_device(ex);
    return rc;
}

// A stop requested mid-run (from inside a folded subtree or a task) ends the
// recursion early, folded nodes included.
int test_saturate_close_stop() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    int rc = TEST_SUCCESS;
    const unsigned long long total = sc_tree_nodes(10);
    for (int v = 0; v < 2; ++v) {
        sc_reset();
        auto tok = stop_source::create();
        if (v == 0) {
            auto f = flow(ex).recurse(ScStopTree<5000>{}).close().finalize();
            f.set_stop_token(tok);
            f.submit((uint32_t)10);
            ex->launch_tasks();
        } else {
            auto f = flow(ex).recurse(ScStopTree<5000>{}).template saturate<64>().close().finalize();
            f.set_stop_token(tok);
            f.submit((uint32_t)10);
            ex->launch_tasks();
        }
        const auto c = sc_counts();
        const bool was = tok.stopped();
        tok.destroy();
        const bool ok = was && c.nodes >= 5000 && c.nodes < total;
        printf("[close stop %s] nodes=%llu (5000 <= n < %llu) folded=%llu stopped=%d %s\n",
               v ? "w64" : "baseline", c.nodes, total, c.folded, (int)was, ok ? "OK" : "FAIL");
        if (!ok) rc = TEST_FAILURE;
    }
    ScExecutor::free_on_device(ex);
    return rc;
}

// The reduce fold itself (sum_reducer has a static combine, so it folds).
template<uint32_t W>
static int sc_reduce_fold_case() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    auto h = sc_saturate<W>(flow(ex).recurse(LeafCountTreeRecurse{}))
                 .reduce(sum_reducer<uint64_t>()).finalize_with_result().submit(kDepth);
    ex->launch_tasks();
    cudaDeviceSynchronize();
    const uint64_t v = h.get();
    ScExecutor::free_on_device(ex);
    printf("[reduce fold W=%u] got %llu expected %llu\n", W, (unsigned long long)v, (unsigned long long)kExpected);
    return v == kExpected ? TEST_SUCCESS : TEST_FAILURE;
}
int test_saturate_reduce_fold() {
    return sc_reduce_fold_case<0>() | sc_reduce_fold_case<1>() | sc_reduce_fold_case<64>() |
           sc_reduce_fold_case<0xFFFFFFFFu>();
}

// ── Deep / skewed recursion (depth >> 100) under .saturate<W>() and .saturate(),
// The close fold is iterative, so no depth cap is involved.
struct ScCaterpillarC {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n, uint32_t leaf) const {
        sc_note_node<Ctx>();
        if (leaf || n == 0) atomicAdd(&sc_leaves, 1ull);
        else { ctx.subtask(ScCaterpillarC{}, 0u, 1u); ctx.subtask(ScCaterpillarC{}, n - 1, 0u); }
        ctx.kill_task();
        return wrap();
    }
};

template<uint32_t W>
static int sc_deep_close_case(const char* name, uint32_t chain, uint32_t spine) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    int rc = TEST_SUCCESS;
    {
        sc_reset();
        auto f = sc_saturate<W>(flow(ex).recurse(ScChain{})).close().finalize();
        f.submit(chain);
        ex->launch_tasks();
        rc |= sc_check(name, sc_counts(), chain + 1ull, 1ull, W == 1u);
    }
    {
        sc_reset();
        auto f = sc_saturate<W>(flow(ex).recurse(ScCaterpillarC{})).close().finalize();
        f.submit(spine, 0u);
        ex->launch_tasks();
        rc |= sc_check(name, sc_counts(), 2ull * spine + 1ull, spine + 1ull, W != 0xFFFFFFFFu);
    }
    ScExecutor::free_on_device(ex);
    return rc;
}
// The auto knee needs a GPU-wide frontier, which a chain never has, so under
// .saturate() these mostly spawn; they still must be exact. Fewer levels there
// (each spawned level is a round). The reduce counterpart is in
// saturate_deep_wrapper.cu (built with ANDES_FOLD_MAX_DEPTH).
int test_saturate_deep_close() {
    return sc_deep_close_case<1>("deep close w1", 1000000, 100000) |
           sc_deep_close_case<2>("deep close w2", 5000, 100000) |
           sc_deep_close_case<0xFFFFFFFFu>("deep close auto", 2000, 1000);
}

// ── frontier .saturate: automatic fold ─────────────────────────────────────
// Once a round is saturated, ctx.spawn() runs the child on this thread right
// after the spawning entry (depth first) instead of writing it to the next
// buffer. Side effects and continuations must match the unfolded run; the
// deepest round reached shows the fold happened.
__device__ unsigned int sf_max_round = 0;
struct SfCap { template<typename... A> __device__ uint32_t operator()(A...) const { return 1u << 16; } };
struct SfTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&sc_nodes, 1ull);
        atomicMax(&sf_max_round, ctx.round());
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return wrap();
    }
};
struct SfChain {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n) const {
        atomicAdd(&sc_nodes, 1ull);
        atomicMax(&sf_max_round, ctx.round());
        if (n > 0) ctx.spawn(n - 1); else atomicAdd(&sc_leaves, 1ull);
        ctx.kill_task();
        return wrap();
    }
};
struct SfLeafOne {
    template<typename Ctx>
    __device__ uint64_t operator()(Ctx& ctx, uint32_t depth) const {
        atomicAdd(&sc_nodes, 1ull);
        if (depth == 0) { atomicAdd(&sc_leaves, 1ull); return 1ull; }
        for (uint32_t k = 0; k < kFan; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return 0ull;
    }
};
template<unsigned long long StopAt>
struct SfStopTree {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t depth) const {
        const unsigned long long c = atomicAdd(&sc_nodes, 1ull) + 1;
        if (c == StopAt) ctx.request_stop();
        if (depth == 0) atomicAdd(&sc_leaves, 1ull);
        else for (uint32_t k = 0; k < kFan; ++k) ctx.spawn(depth - 1);
        ctx.kill_task();
        return wrap();
    }
};
static unsigned sf_round() { unsigned v = 0; cudaMemcpyFromSymbol(&v, sf_max_round, 4); return v; }
static void sf_reset() { const unsigned z = 0; cudaMemcpyToSymbol(sf_max_round, &z, 4); sc_reset(); }

template<uint32_t W>
static int sf_tree_case(const char* name, uint32_t depth, bool expect_fold) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sf_reset();
    auto f = sc_saturate<W>(flow(ex).frontier(SfTree{}, SfCap{})).finalize();
    f.submit(depth);
    ex->launch_tasks();
    const auto c = sc_counts();
    const unsigned r = sf_round();
    ScExecutor::free_on_device(ex);
    int rc = sc_check(name, c, sc_tree_nodes(depth), sc_pow(kFan, depth), false);
    printf("  deepest round=%u (unfolded: %u)\n", r, depth);
    if (expect_fold && r >= depth) rc = TEST_FAILURE;
    if (!expect_fold && W == 0u && r != depth) rc = TEST_FAILURE;
    return rc;
}
int test_saturate_frontier_tree() {
    return sf_tree_case<0>("frontier baseline", 9, false) | sf_tree_case<1>("frontier w1", 9, true) |
           sf_tree_case<64>("frontier w64", 9, true) | sf_tree_case<1024>("frontier w1024", 9, true) |
           sf_tree_case<0xFFFFFFFFu>("frontier auto", 10, false);
}
int test_saturate_frontier_deep_chain() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sf_reset();
    auto f = flow(ex).frontier(SfChain{}, SfCap{}).template saturate<1>().finalize();
    f.submit((uint32_t)100000);
    ex->launch_tasks();
    const auto c = sc_counts();
    const unsigned r = sf_round();
    ScExecutor::free_on_device(ex);
    int rc = sc_check("frontier deep chain w1", c, 100001ull, 1ull, false);
    printf("  deepest round=%u (want 0: folded in the seed round)\n", r);
    return (rc == TEST_SUCCESS && r == 0) ? TEST_SUCCESS : TEST_FAILURE;
}
template<uint32_t W>
static int sf_reduce_case(const char* name) {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sf_reset();
    auto h = sc_saturate<W>(flow(ex).frontier(SfLeafOne{}, SfCap{})).reduce(sum_reducer<uint64_t>())
                 .finalize_with_result().submit((uint32_t)8);
    ex->launch_tasks();
    const uint64_t v = h.get();
    const auto c = sc_counts();
    ScExecutor::free_on_device(ex);
    int rc = sc_check(name, c, sc_tree_nodes(8), sc_pow(kFan, 8), false);
    if (v != sc_pow(kFan, 8)) { printf("  sum=%llu FAIL\n", (unsigned long long)v); rc = TEST_FAILURE; }
    return rc;
}
int test_saturate_frontier_reduce() {
    return sf_reduce_case<0>("frontier->reduce baseline") | sf_reduce_case<16>("frontier->reduce w16") |
           sf_reduce_case<1>("frontier->reduce w1");
}
int test_saturate_frontier_stop() {
    auto* ex = sc_make_executor();
    if (!ex) return TEST_FAILURE;
    sf_reset();
    auto tok = stop_source::create();
    auto f = flow(ex).frontier(SfStopTree<5000>{}, SfCap{}).template saturate<64>().finalize();
    f.set_stop_token(tok);
    f.submit((uint32_t)10);
    ex->launch_tasks();
    const auto c = sc_counts();
    const bool was = tok.stopped();
    tok.destroy();
    ScExecutor::free_on_device(ex);
    const bool ok = was && c.nodes >= 5000 && c.nodes < sc_tree_nodes(10);
    printf("[frontier stop w64] nodes=%llu stopped=%d %s\n", c.nodes, (int)was, ok ? "OK" : "FAIL");
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}
