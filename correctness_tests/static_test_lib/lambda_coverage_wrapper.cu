// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

// Lambda-based correctness coverage across the Flow operator surface.
//
// Every test in this file uses lambdas where the corresponding test in the
// per-operator suite uses a named struct functor. The point is twofold:
//   1. Verify that lambdas work as drop-in replacements for struct functors
//      across operators (no silent breakage, no false-positive diagnostics).
//   2. Exercise the auto-wrap path, `[] __device__ (auto& ctx, ...)` idiom,
//      and lambda capture against device pointers in a single place.
//
// What's NOT lambda-only here:
//   - Reducers — extended __device__ lambdas are not default-constructible
//     under nvcc, so `make_reducer(...)` requires struct functors. We use
//     the canned `andes::sum_reducer<T>()` / `min_reducer<T>()` /
//     `max_reducer<T>()` helpers (which still ARE struct-backed under the
//     hood, but read as named values, not types).
//   - `ctx.subtask(F{}, args)` in recurse — F must be default-constructible.
//     The .recurse() argument itself is a lambda; the spawned subtask uses
//     a small named struct (`LcLeaf`).

#include "lambda_coverage_wrapper.h"

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

namespace {

inline void ensure_lc_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

TestExecutor* make_exec_small() {
    return TestExecutor::generate_on_device(10, 1000, 100, 64);
}

TestExecutor* make_exec_medium() {
    return TestExecutor::generate_on_device(16, 10000, 500, 128);
}

// Leaf used by recurse tests: a struct so it is default-constructible
// when passed to ctx.subtask().
struct LcLeaf {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t v) const {
        return wrap(v);
    }
};

} // namespace

// ═══════════════════════════════════════════════════════════════════
// for_each (4)
// ═══════════════════════════════════════════════════════════════════

int test_lc_for_each_dims1() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id() + 1));
        })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;  // 1+2+...+10
}

int test_lc_for_each_dims2() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // 2x3 grid: 6 cells, each transform returns 1. Sum = 6.
    // (Using `get_coords()` here would require opting out of the inline
    //  Group 0 path — LightCtx omits it. Keep the test focused on
    //  "DIMS<2>(...) expands correctly with a lambda".)
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int) { return DIMS<2>(2, 3); })
        .transform([] __device__ (auto& ctx, int) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_for_each_dims3() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // 2x2x2 grid: 8 cells, each transform returns 1. Sum = 8.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int) { return DIMS<3>(2, 2, 2); })
        .transform([] __device__ (auto& ctx, int) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 8) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_for_each_may_be_empty() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // DIMS<1>(0) — for_each must accept zero-sized expansions when the
    // .may_be_empty() builder hint is set. Reduce default is 0.
    auto f = flow(e)
        .for_each(for_each_builder([] __device__ (auto& ctx, int) {
            return DIMS<1>(0);
        }).may_be_empty())
        .transform([] __device__ (auto& ctx, int) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// transform (4)
// ═══════════════════════════════════════════════════════════════════

int test_lc_transform_scalar_autowrap() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Lambda returns a bare `int` — framework auto-wraps to CudaTuple<int>.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return static_cast<int>(ctx.get_task_id()) + 1;  // raw scalar
        })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_transform_explicit_wrap() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_transform_multi_arg_passthrough() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Two-arg input flowing through transform-of-pair, then sum the
    // first elements: tid + (tid * 2) -> sum should be sum(tid) +
    // 2*sum(tid) = 3*55 = 165 for tid in 1..10.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            int t = static_cast<int>(ctx.get_task_id()) + 1;
            return wrap(t, t * 2);
        })
        .transform([] __device__ (auto& ctx, int a, int b) {
            return wrap(a + b);
        })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 165) ? TEST_SUCCESS : TEST_FAILURE;  // sum(t + 2t) = 3 * 55
}

int test_lc_transform_block_tuned() {
    ensure_lc_allocator();
    auto* e = make_exec_medium();
    if (!e) return TEST_FAILURE;

    // .block<N>() tuning around a transform lambda.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform(op_builder([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        }).block<32>())
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// filter (3)
// ═══════════════════════════════════════════════════════════════════

int test_lc_filter_pass_all() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .filter   ([] __device__ (auto& ctx, int x) { return x > 0; })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_filter_mod_two() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Sum of even numbers in 1..10 = 2+4+6+8+10 = 30.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .filter   ([] __device__ (auto& ctx, int x) { return (x & 1) == 0; })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 30) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_filter_chained_two() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Two filters: x > 3 AND x < 8. Survivors: 4, 5, 6, 7. Sum = 22.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .filter   ([] __device__ (auto& ctx, int x) { return x > 3; })
        .filter   ([] __device__ (auto& ctx, int x) { return x < 8; })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 22) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// reduce (3) — sum_reducer / min_reducer / max_reducer
// ═══════════════════════════════════════════════════════════════════

int test_lc_reduce_sum_with_lambda_upstream() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_reduce_min_with_lambda_upstream() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Values: tid in 0..9, plus 100 for tid==4 (so min stays at 0).
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            int t = static_cast<int>(ctx.get_task_id());
            return wrap(t == 4 ? 100 : t);
        })
        .reduce(andes::min_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_reduce_max_with_lambda_upstream() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            int t = static_cast<int>(ctx.get_task_id());
            return wrap(t == 4 ? 100 : t);
        })
        .reduce(andes::max_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 100) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// aggregate (3) — collect into ConcurrentVector
// ═══════════════════════════════════════════════════════════════════

int test_lc_aggregate_ints() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Aggregate 1..10 → ConcurrentVector<int>*; downstream transform
    // reports vec->size() which we reduce as the count.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .aggregate([] __device__ (auto& ctx, int x) { return wrap(x); })
        .transform([] __device__ (auto& ctx, auto* vec) {
            return wrap(static_cast<int>(vec->size()));
        });

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 10) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_aggregate_pairs() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Same shape as above but pairs (int, int).
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            int t = static_cast<int>(ctx.get_task_id()) + 1;
            return wrap(t, t * 2);
        })
        .aggregate([] __device__ (auto& ctx, int a, int b) { return wrap(a, b); })
        .transform([] __device__ (auto& ctx, auto* vec) {
            return wrap(static_cast<int>(vec->size()));
        });

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 10) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_aggregate_large() {
    ensure_lc_allocator();
    auto* e = make_exec_medium();
    if (!e) return TEST_FAILURE;

    // 1000 entries.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) { return wrap(1); })
        .aggregate([] __device__ (auto& ctx, int x) { return wrap(x); })
        .transform([] __device__ (auto& ctx, auto* vec) {
            return wrap(static_cast<int>(vec->size()));
        });

    auto handle = f.finalize_with_result().submit(1000);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 1000) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// subflow (3) — must be a flow object, NOT a lambda. The .subflow(...)
// API only accepts a flow; lambdas would not provide the same
// task-boundary semantics. These mirror the existing subflow_wrapper.cu
// patterns: subflow as the last step, or subflow followed by a
// transform — subflow → reduce is not a supported shape.
// ═══════════════════════════════════════════════════════════════════

int test_lc_subflow_basic() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Subflow as the last step. submit(7) → (7+10) = 17.
    auto sub = flow(e)
        .transform([] __device__ (auto& ctx, int x) { return wrap(x + 10); });

    auto outer = flow(e).subflow(sub);

    auto handle = outer.finalize_with_result().submit(7);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 17) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_subflow_nested() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Nested subflows (the canonical pattern from subflow_wrapper.cu).
    // submit(5) → inner(5)=5*2=10 → outer(10)=10+1=11.
    auto inner = flow(e)
        .transform([] __device__ (auto& ctx, int x) { return wrap(x * 2); });

    auto outer_sub = flow(e)
        .subflow(inner)
        .transform([] __device__ (auto& ctx, int x) { return wrap(x + 1); });

    auto main_flow = flow(e).subflow(outer_sub);

    auto handle = main_flow.finalize_with_result().submit(5);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 11) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_subflow_followed_by_transform() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // subflow → transform — supported boundary. submit(7) → (7+10)*2 = 34.
    auto sub = flow(e)
        .transform([] __device__ (auto& ctx, int x) { return wrap(x + 10); });

    auto outer = flow(e)
        .subflow(sub)
        .transform([] __device__ (auto& ctx, int v) { return wrap(v * 2); });

    auto handle = outer.finalize_with_result().submit(7);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 34) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// device_subflow — not covered here. The runtime API needs the lambda
// to capture the executor pointer AND give an explicit DeviceFuture<T>*
// return type AND construct a nested flow that gets device_finalize()'d
// — every existing test for it (see device_flow_tests.*) uses a struct
// functor that holds the executor as a member. Lambdas work in
// principle but the boilerplate negates the readability win, so we
// keep the lambda-coverage suite focused on the operators where the
// lambda form is the natural one.
//
// ═══════════════════════════════════════════════════════════════════
// recurse (3) — lambda recurse body, struct subtask
// ═══════════════════════════════════════════════════════════════════

int test_lc_recurse_basic() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Lambda spawns N leaf children via the LcLeaf struct functor.
    // Total tasks = 1 (root) + N (children); transform yields 1 per task.
    auto f = flow(e)
        .recurse([] __device__ (auto& ctx, uint64_t n) {
            for (uint64_t i = 0; i < n; ++i) {
                ctx.subtask(LcLeaf{}, (uint64_t)0);
            }
            return wrap(n);
        })
        .transform([] __device__ (auto& ctx, uint64_t) { return wrap((uint64_t)1); })
        .reduce(andes::sum_reducer<uint64_t>());

    auto handle = f.finalize_with_result().submit((uint64_t)5);
    e->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 6ULL) ? TEST_SUCCESS : TEST_FAILURE;  // root + 5 leaves
}

int test_lc_recurse_tree_depth() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Lambda recurse body that decides per-input whether to fan out. The
    // children are leaves (struct), so we don't need self-recursion in the
    // lambda — we still demonstrate that .recurse() accepts a lambda.
    // input 4 → 4 leaves + root = 5 tasks reaching transform.
    auto f = flow(e)
        .recurse([] __device__ (auto& ctx, uint64_t depth) {
            if (depth > 0) {
                for (uint64_t i = 0; i < depth; ++i) {
                    ctx.subtask(LcLeaf{}, (uint64_t)0);
                }
            }
            return wrap(depth);
        })
        .transform([] __device__ (auto& ctx, uint64_t) { return wrap((uint64_t)1); })
        .reduce(andes::sum_reducer<uint64_t>());

    auto handle = f.finalize_with_result().submit((uint64_t)4);
    e->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 5ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_recurse_with_filter() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Same as recurse_basic but with a filter before reduce. All tasks
    // produce 1 (so filter x > 0 passes all). Total = 6.
    auto f = flow(e)
        .recurse([] __device__ (auto& ctx, uint64_t n) {
            for (uint64_t i = 0; i < n; ++i) {
                ctx.subtask(LcLeaf{}, (uint64_t)0);
            }
            return wrap(n);
        })
        .transform([] __device__ (auto& ctx, uint64_t) { return wrap((uint64_t)1); })
        .filter   ([] __device__ (auto& ctx, uint64_t x) { return x > 0; })
        .reduce(andes::sum_reducer<uint64_t>());

    auto handle = f.finalize_with_result().submit((uint64_t)5);
    e->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 6ULL) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// frontier (3)
// ═══════════════════════════════════════════════════════════════════

int test_lc_frontier_spawn() {
    ensure_lc_allocator();
    auto* e = TestExecutor::generate_on_device(16, 100000, 1000, 256);
    if (!e) return TEST_FAILURE;

    // Lambda calls ctx.spawn() to fan out 5 children with value 0 (leaves);
    // each leaf flows through transform → reduce.
    // Total tasks reaching reduce: 1 root + 5 leaves = 6.
    auto f = flow(e)
        .frontier(
            [] __device__ (auto& ctx, uint32_t value) {
                if (value > 0) {
                    for (uint32_t i = 0; i < value; ++i) ctx.spawn((uint32_t)0);
                }
                return wrap(value);
            },
            [] __device__ (uint32_t value) { return value + 1; })
        .transform([] __device__ (auto& ctx, uint32_t) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit((uint32_t)5);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 6) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_frontier_reserve_write() {
    ensure_lc_allocator();
    auto* e = TestExecutor::generate_on_device(16, 100000, 1000, 256);
    if (!e) return TEST_FAILURE;

    // Lambda uses ctx.reserve + ctx.write — should collapse N atomic
    // spawns into one reserve. Spawns 4 leaves; total = 1 + 4 = 5.
    auto f = flow(e)
        .frontier(
            [] __device__ (auto& ctx, uint32_t value) {
                if (value > 0) {
                    uint32_t base = ctx.reserve(value);
                    for (uint32_t i = 0; i < value; ++i) {
                        ctx.write(base + i, (uint32_t)0);
                    }
                }
                return wrap(value);
            },
            [] __device__ (uint32_t value) { return value + 1; })
        .transform([] __device__ (auto& ctx, uint32_t) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit((uint32_t)4);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 5) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_frontier_with_reduce() {
    ensure_lc_allocator();
    auto* e = TestExecutor::generate_on_device(16, 100000, 1000, 256);
    if (!e) return TEST_FAILURE;

    // Spawn no children (value==0 always — root only). Reduce sees 1.
    auto f = flow(e)
        .frontier(
            [] __device__ (auto& ctx, uint32_t /*value*/) {
                return wrap((uint32_t)0);
            },
            [] __device__ (uint32_t /*value*/) { return 1u; })
        .transform([] __device__ (auto& ctx, uint32_t) { return wrap(1); })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit((uint32_t)0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 1) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// carry/readd — not covered in this lambda suite. The .carry() lambda
// must return a *nested* `wrap(carried, passthrough)` tuple, and an
// nvcc 12.8 deduction quirk on extended-lambda closures appears to flatten
// the nested return when computing `result_type_with_args`, breaking the
// framework's `CarryExtract::get<0>()` decomposition. The existing
// `carry_readd_tests` (struct functors) covers the operator already.
//
// ═══════════════════════════════════════════════════════════════════
// while_loop (1) — like .subflow(...), the body parameter must be a
// flow<...> object, NOT a lambda. The signature
// `while_loop(ConditionFunctor, flow<Exec, SubHolders...>)` enforces
// this at the type level: a lambda passed as the body fails template
// argument deduction. The CONDITION argument is a regular functor and
// can be a lambda; the BODY argument is a flow.
// ═══════════════════════════════════════════════════════════════════

int test_lc_while_loop_decrement() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    int* d_result = nullptr;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0xFF, sizeof(int));

    // Body must be a flow object (the type system rejects a lambda here).
    auto body = flow(e)
        .transform([] __device__ (auto& ctx, int x) { return wrap(x - 1); });

    auto f = flow(e)
        .while_loop([] __device__ (auto& ctx, int x) { return x > 0; }, body)
        .transform([d_result] __device__ (auto& ctx, int x) {
            *d_result = x;
            return wrap(x);
        });

    f.finalize().submit(5);
    e->launch_tasks();
    cudaDeviceSynchronize();

    int h = -1;
    cudaMemcpy(&h, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    TestExecutor::free_on_device(e);
    return (h == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// close (1)
// ═══════════════════════════════════════════════════════════════════

int test_lc_close_forwarding() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // for_each fans out 10, transform to tid+1, close() barriers and
    // picks one thread's args, then sum. Result should be tid+1 for
    // some single tid in 1..10 (we just check it lands in the range).
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .close()
        .transform([] __device__ (auto& ctx, int x) { return wrap(x); });

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v >= 1 && v <= 10) ? TEST_SUCCESS : TEST_FAILURE;
}

// ═══════════════════════════════════════════════════════════════════
// multi-op chains (2)
// ═══════════════════════════════════════════════════════════════════

int test_lc_chain_foreach_transform_filter_reduce() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Same as the diagnostic happy-path but doubled and filtered to
    // evens: tid in 1..10, transform doubles → 2..20 step 2, filter
    // keeps x % 4 == 0 → 4, 8, 12, 16, 20. Sum = 60.
    auto f = flow(e)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap((static_cast<int>(ctx.get_task_id()) + 1) * 2);
        })
        .filter   ([] __device__ (auto& ctx, int x) { return (x % 4) == 0; })
        .reduce(andes::sum_reducer<int>());

    auto handle = f.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 60) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lc_chain_pipe_syntax() {
    ensure_lc_allocator();
    auto* e = make_exec_small();
    if (!e) return TEST_FAILURE;

    // Same as method-chain version but using `|`. Verifies that the
    // operator| overloads work with lambda arguments end-to-end.
    auto piped =
          flow(e)
        | andes::for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        | andes::transform([] __device__ (auto& ctx, int) {
              return wrap(static_cast<int>(ctx.get_task_id()) + 1);
          })
        | andes::filter   ([] __device__ (auto& ctx, int x) { return (x & 1) == 0; })
        | andes::reduce(andes::sum_reducer<int>());

    auto handle = piped.finalize_with_result().submit(10);
    e->launch_tasks();
    cudaDeviceSynchronize();
    int v = handle.get();
    TestExecutor::free_on_device(e);
    return (v == 30) ? TEST_SUCCESS : TEST_FAILURE;  // 2+4+6+8+10
}
