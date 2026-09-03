// ANDES_SPLIT_OK — helper __global__ kernels are `static`; init helpers are
// `inline`. Functor structs live at TU scope (not in an anonymous namespace)
// so the cudafe1 stub generator stays happy with heavy templates.
//
// Operation-composition matrix: verifies that operations feed into each other
// across a broad grid of adjacencies and terminal positions, memory-clean.
// Motivated by two composability bugs (terminal aggregate_by_key failing to
// compile; a filter fused before a sink breaking finalize). Each chain is
// deterministic where possible (reduce sink → exact sum); close-winner chains
// assert an invariant range instead.

#include "composition_matrix_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/operations/lambda_reducer.cuh>   // sum_reducer<T>() for deterministic_reduce
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

inline void ensure_allocator_comp() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        initialized = true;
    }
}

static TestExecutor* make_exec() {
    return TestExecutor::generate_on_device(32, 1'000'000, 4'000, 1024);
}

// ── Functors (int stream threaded from a submit() seed) ──────────────────
struct Spawn8   { template<class C> __device__ DIMS<1> operator()(C& c, int s) const { return DIMS<1>(8); } };
struct Tid1     { template<class C> __device__ CudaTuple<int> operator()(C& c, int s) const { return wrap((int)c.get_task_id() + 1); } };  // 1..8
struct IncI     { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x + 1); } };
struct TimesTwo { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x * 2); } };
struct EvenI    { template<class C> __device__ bool operator()(C& c, int x) const { return (x % 2) == 0; } };  // keeps 2,4,6,8
struct KeepAllI { template<class C> __device__ bool operator()(C& c, int x) const { return true; } };
struct CollectI { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x); } };
struct VecSizeU64 {
    template<class C, class V> __device__ CudaTuple<uint64_t> operator()(C& c, V* v) const { return wrap((uint64_t)v->size()); }
};
struct SpawnVecSize {
    template<class C, class V> __device__ DIMS<1> operator()(C& c, V* v) const { return DIMS<1>(v->size()); }
};
struct OneFromVec {
    template<class C, class V> __device__ CudaTuple<uint64_t> operator()(C& c, V* v) const { return wrap((uint64_t)1); }
};

struct SumReducerInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};
struct SumReducerU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

// Re-fan / nesting functors.
struct SpawnX     { template<class C> __device__ DIMS<1> operator()(C& c, int x) const { return DIMS<1>(x); } };  // fan out by the incoming value
struct OneU64FromI{ template<class C> __device__ CudaTuple<uint64_t> operator()(C& c, int x) const { return wrap((uint64_t)1); } };
struct AddOne     { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x + 1); } };
struct MulTwo     { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x * 2); } };
struct Decrement  { template<class C> __device__ CudaTuple<int> operator()(C& c, int x) const { return wrap(x - 1); } };
struct GTZero     { template<class C> __device__ bool operator()(C& c, int x) const { return x > 0; } };

// Binary-tree recurse: internal nodes spawn 2 children (contribute 0), leaves
// contribute 1. Sum over the tree = number of leaves = 2^depth. (Kept in the
// prelude so every split per-test TU sees it.)
struct TreeRecurse {
    template<class C> __device__ int operator()(C& ctx, int depth) const {
        if (depth > 0) { ctx.subtask(TreeRecurse{}, depth - 1); ctx.subtask(TreeRecurse{}, depth - 1); return 0; }
        return 1;
    }
};

// Frontier: each entry spawns `value` children (value 0) and produces 1 for the
// continuation. Root(v) -> 1 + v entries, each contributing 1.
struct FrontierSpawnProduce {
    template<class C> __device__ CudaTuple<int> operator()(C& ctx, int value) {
        if (value > 0) for (int i = 0; i < value; ++i) ctx.spawn(0);
        return wrap(1);   // don't kill -> flows to the continuation op
    }
};
struct FrontierCap { __device__ uint32_t operator()(int value) const { return 1024; } };

// Wave: advances a generation counter each round; the selector terminates at
// `Rounds`. Carries the gen value; a terminal reduce folds the final value.
struct WaveGen {
    template<class C> __device__ CudaTuple<int> operator()(C& ctx, int gen) const { return wrap(gen); }
};
template<int Rounds>
struct WaveSel {
    __device__ uint32_t operator()(int& gen) const { ++gen; return (gen < Rounds) ? 1u : 0u; }
};

// ── Baselines: for_each → transform → reduce (sum of 1..8 = 36) ──────────
int test_comp_foreach_transform_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 36) ? TEST_SUCCESS : TEST_FAILURE;
}

// transform → transform → reduce  (2..9 = 44)
int test_comp_transform_transform_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).transform(IncI{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 44) ? TEST_SUCCESS : TEST_FAILURE;
}

// filter → reduce  (evens 2+4+6+8 = 20)
int test_comp_filter_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(EvenI{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 20) ? TEST_SUCCESS : TEST_FAILURE;
}

// filter(keep-all) → reduce  (36)
int test_comp_filter_all_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(KeepAllI{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 36) ? TEST_SUCCESS : TEST_FAILURE;
}

// reduce → transform  (36 → *2 = 72): a sink result feeding a pipe op.
int test_comp_reduce_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .transform(TimesTwo{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 72) ? TEST_SUCCESS : TEST_FAILURE;
}

// aggregate → transform  (vector of 8 → size 8): sink vector → pipe op.
int test_comp_aggregate_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .aggregate(CollectI{}).transform(VecSizeU64{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    uint64_t r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// aggregate → for_each → transform → reduce  (vec size 8 → spawn 8 → 1 each → 8):
// a sink vector re-fanned by a downstream for_each.
int test_comp_aggregate_foreach_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .aggregate(CollectI{})
                    .for_each(SpawnVecSize{}).transform(OneFromVec{})
                    .reduce(ReducerWrapper<SumReducerU64>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    uint64_t r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// close → transform (winner-forwarded): result = winner_tid+1, winner in 1..8.
int test_comp_close_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).close().transform(IncI{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r >= 2 && r <= 9) ? TEST_SUCCESS : TEST_FAILURE;
}

// filter → close → transform: filter keeps evens, close forwards one even
// winner w in {2,4,6,8}, +1 => odd in {3,5,7,9}.
int test_comp_filter_close_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(EvenI{})
                    .close().transform(IncI{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    bool ok = (r == 3 || r == 5 || r == 7 || r == 9);
    return (cudaGetLastError() == cudaSuccess && ok) ? TEST_SUCCESS : TEST_FAILURE;
}

// close → reduce: close forwards one winner (1..8); reduce over the single
// value == that winner.
int test_comp_close_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).close()
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r >= 1 && r <= 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// close as terminal (no result future): must run clean (barrier side effect).
int test_comp_close_terminal() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    flow(e).for_each(Spawn8{}).transform(Tid1{}).close().finalize().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError(); TestExecutor::free_on_device(e);
    return (err == cudaSuccess) ? TEST_SUCCESS : TEST_FAILURE;
}

// reduce → for_each → reduce: a scalar sink result re-fanned by a downstream
// for_each. reduce=36 → spawn 36 → 1 each → sum 36.
int test_comp_reduce_foreach_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .for_each(SpawnX{}).transform(OneU64FromI{})
                    .reduce(ReducerWrapper<SumReducerU64>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    uint64_t r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 36) ? TEST_SUCCESS : TEST_FAILURE;
}

// filter → for_each → reduce: filter keeps {2,4,6,8}, each fans out by its
// value (2+4+6+8 = 20 children), 1 each → 20.
int test_comp_filter_foreach_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(EvenI{})
                    .for_each(SpawnX{}).transform(OneU64FromI{})
                    .reduce(ReducerWrapper<SumReducerU64>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    uint64_t r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 20) ? TEST_SUCCESS : TEST_FAILURE;
}

// aggregate → close → transform: the aggregated vector pointer passes through
// a barrier, then a transform reads its size (8).
int test_comp_aggregate_close_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .aggregate(CollectI{}).close().transform(VecSizeU64{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    uint64_t r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// subflow → reduce: a subflow yields a single value ((5+1)*2 = 12); reduce
// over that single value == 12.
int test_comp_subflow_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto sub = flow(e).transform(AddOne{}).transform(MulTwo{});
    auto h = flow(e).subflow(sub)
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(5);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 12) ? TEST_SUCCESS : TEST_FAILURE;
}

// while_loop → reduce: loop decrements 5 down to 0; reduce over the single
// final value == 0.
int test_comp_while_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto body = flow(e).transform(Decrement{});
    auto h = flow(e).while_loop(GTZero{}, body)
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(5);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ── Added interleavings (fill composition-matrix gaps) ───────────────────────

// filter → filter → reduce  (evens ∩ keep-all = 2+4+6+8 = 20)
int test_comp_filter_filter_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(EvenI{}).filter(KeepAllI{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 20) ? TEST_SUCCESS : TEST_FAILURE;
}

// filter → transform → reduce  (filter NOT adjacent to the sink; evens+1 = 3+5+7+9 = 24)
int test_comp_filter_transform_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).filter(EvenI{}).transform(IncI{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 24) ? TEST_SUCCESS : TEST_FAILURE;
}

// reduce → filter → transform  (sink result feeds a filter then a pipe op; 36 kept → *2 = 72)
int test_comp_reduce_filter_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .filter(GTZero{}).transform(TimesTwo{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 72) ? TEST_SUCCESS : TEST_FAILURE;
}

// deep transform fusion → reduce  ((x+1+1)*2 over 1..8 = sum(3..10)*2 = 104)
int test_comp_transform_chain_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{}).transform(IncI{}).transform(IncI{}).transform(TimesTwo{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 104) ? TEST_SUCCESS : TEST_FAILURE;
}

// recurse → reduce  (adjacent; binary tree depth 4 = 16 leaves)
int test_comp_recurse_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).recurse(TreeRecurse{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(4);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 16) ? TEST_SUCCESS : TEST_FAILURE;
}

// ── Structural interleavings ─────────────────────────────────────────────────

// deterministic_reduce → transform  (sum 1..8 = 36 -> *2 = 72): det sink feeds a pipe op
int test_comp_detreduce_transform() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).for_each(Spawn8{}).transform(Tid1{})
                    .deterministic_reduce(sum_reducer<int>())
                    .transform(TimesTwo{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 72) ? TEST_SUCCESS : TEST_FAILURE;
}

// subflow → transform → reduce  (sub yields (5+1)*2=12; *2=24; reduce = 24).
// NOTE: transform (not filter) after a subflow — transform unwraps the
// subflow's DeviceFuture result, whereas filter passes it through unchanged, so
// subflow→filter→reduce currently fails to compile (typed reduce kernel gets a
// DeviceFuture<int>* instead of int). That's a known composition gap.
int test_comp_subflow_transform_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto sub = flow(e).transform(AddOne{}).transform(MulTwo{});
    auto h = flow(e).subflow(sub).transform(TimesTwo{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(5);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 24) ? TEST_SUCCESS : TEST_FAILURE;
}

// frontier → transform → reduce  (root(3)+3 children = 4 entries, each 1 -> *2 -> sum 8)
int test_comp_frontier_transform_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).frontier(FrontierSpawnProduce{}, FrontierCap{})
                    .transform(TimesTwo{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(3);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

// wave → reduce  (wave advances gen 0..5 then terminates; reduce folds final gen = 5)
int test_comp_wave_reduce() {
    ensure_allocator_comp();
    TestExecutor* e = make_exec(); if (!e) return TEST_FAILURE;
    auto h = flow(e).wave(WaveGen{}, WaveSel<5>{})
                    .reduce(ReducerWrapper<SumReducerInt>{})
                    .finalize_with_result().submit(0);
    e->launch_tasks(); cudaDeviceSynchronize();
    int r = h.get(); TestExecutor::free_on_device(e);
    return (cudaGetLastError() == cudaSuccess && r == 5) ? TEST_SUCCESS : TEST_FAILURE;
}
