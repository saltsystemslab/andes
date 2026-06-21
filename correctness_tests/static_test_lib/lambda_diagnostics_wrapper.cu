// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "lambda_diagnostics_wrapper.h"

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/lambda_diagnostics.cuh>
#include "gallatin_allocator_inst.h"

#include <cuda_runtime.h>
#include <type_traits>

using namespace andes;
using namespace andes::diagnostics;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

namespace {

inline void ensure_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ─── Fixtures for the signature SFINAE probe ────────────────────────────
// Verify that `is_invocable_with_ctx_v` accepts well-formed shapes and
// rejects malformed ones. These static_asserts compile only when the
// trait returns the expected booleans — that IS the test.

struct DummyCtx {};

struct GoodFunctor {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int x) const { return x; }
};

struct WrongArgFunctor {
    template<typename Ctx>
    __device__ int operator()(Ctx& ctx, int x, int y) const { return x + y; }
};

struct NoCtxFunctor {
    __device__ int operator()(int x) const { return x; }
};

static_assert(is_invocable_with_ctx_v<GoodFunctor, DummyCtx, int>,
              "trait must accept a well-formed (ctx, value) functor");
static_assert(!is_invocable_with_ctx_v<GoodFunctor, DummyCtx, int, int>,
              "trait must reject extra args");
static_assert(!is_invocable_with_ctx_v<GoodFunctor, DummyCtx>,
              "trait must reject missing args");
static_assert(!is_invocable_with_ctx_v<NoCtxFunctor, DummyCtx, int>,
              "trait must reject a functor that omits Context&");
static_assert(is_invocable_with_ctx_v<WrongArgFunctor, DummyCtx, int, int>,
              "trait must accept a (ctx, int, int) functor when probed with that shape");

} // namespace

int test_lambda_diagnostics_traits() {
    // Reaching this line means every file-scope static_assert above
    // passed at compile time — the trait predicates work as documented.
    return TEST_SUCCESS;
}

// ─── Happy path: a full lambda-driven flow that must still compile and
// produce the expected result after the new diagnostics landed. Mirrors
// test_simple_sum_reducer's expected sum (1..10 == 55) but uses lambdas
// at for_each / transform / filter so the new asserts have something to
// chew on. The reduce stage uses andes::sum_reducer<int>() — lambdas at
// reduce are out of scope for this work (see lambda_custom_reducer.cu).
int test_lambda_diagnostics_happy_path() {
    ensure_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int)   {
            return wrap(static_cast<int>(ctx.get_task_id() + 1));
        })
        .filter   ([] __device__ (auto& ctx, int x) { return x > 0; })
        .reduce(andes::sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(10);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    TestExecutor::free_on_device(executor);

    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}
