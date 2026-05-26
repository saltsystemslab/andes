// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

// Regression test for the `TraceFlowTypes::NextContext is private`
// access-check bug (see commit 0d79d21).
//
// The whole value of this test is COMPILE-TIME: if the TU here compiles,
// the bug is absent. Once the file is registered in CMake and added to
// all_tests, every build re-validates the fix.
//
// Triggering pattern (variant F from debug/cudatuple_static_assert_repro.cu):
//
//   1. Define a __host__ function that instantiates a flow whose REDUCE
//      stage carries a `CudaTuple<X, Y, ...>` value type. This drives
//      andes::TraceFlowTypes<..., CudaTuple<X,Y,...>...> through its
//      public `type` alias, which (before the fix) referenced an inner
//      `NextContext` that lived in TraceFlowTypes' private section.
//
//   2. AFTER that function, at namespace scope, mention the same
//      CudaTuple specialisation (here via a static_assert on andes
//      traits). With the buggy `private:` layout, the compiler re-ran
//      the access check on `NextContext` in EXTERNAL context and
//      failed; the error was reported at the static_assert line even
//      though the user's code didn't touch NextContext.
//
//   3. Repeat with two-arg + three-arg + scalar value types to exercise
//      multiple TraceFlowTypes specialisations in one TU. If any single
//      access path regresses, the build fails.

#include "traceflow_access_wrapper.h"

#include <cuda_runtime.h>

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>

using namespace andes;
using TraceFlowAccessExec = andes::Executor<andes::GpuTaskBase*>;

namespace traceflow_access_check {

// ─── Common upstream helpers (CudaTuple-valued chain) ─────────────────
struct FanOut {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t /*seed*/, uint32_t count) const {
        return DIMS<1>(count);
    }
};

// CudaTuple<int, int> upstream — drives TraceFlowTypes through a
// two-arg tuple specialisation.
struct MakeInputDual {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx& ctx, uint32_t seed, uint32_t) const {
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(tid + (int32_t)seed, tid - (int32_t)seed);
    }
};

struct PairThrough {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx&, int32_t a, int32_t b) const {
        return wrap(a, b);
    }
};

struct PairFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int32_t, int32_t) const { return true; }
};

struct PairReducer {
    using value_type = CudaTuple<int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, int32_t a, int32_t b) {
        int32_t old_a = atomicAdd(&acc->template get<0>(), a);
        int32_t old_b = atomicAdd(&acc->template get<1>(), b);
        return value_type{old_a, old_b};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0}; }
};

// CudaTuple<int, int, int> upstream — drives a different TraceFlowTypes
// specialisation in the same TU.
struct MakeInputTriple {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t, int32_t> operator()(Ctx& ctx, uint32_t seed, uint32_t) const {
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(tid + (int32_t)seed, tid - (int32_t)seed, tid * 2);
    }
};

struct TripleThrough {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t, int32_t> operator()(Ctx&, int32_t a, int32_t b, int32_t c) const {
        return wrap(a, b, c);
    }
};

struct TripleFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int32_t, int32_t, int32_t) const { return true; }
};

struct TripleReducer {
    using value_type = CudaTuple<int32_t, int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, int32_t a, int32_t b, int32_t c) {
        int32_t old_a = atomicAdd(&acc->template get<0>(), a);
        int32_t old_b = atomicAdd(&acc->template get<1>(), b);
        int32_t old_c = atomicAdd(&acc->template get<2>(), c);
        return value_type{old_a, old_b, old_c};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0, 0}; }
};

// ─── Flow definitions that instantiate TraceFlowTypes ─────────────────
// Each function below must be ODR-defined so the compiler actually walks
// `TraceFlowTypes<..., CudaTuple<...>...>::type` and registers the
// instantiation. Marking them `inline` keeps the symbol weak so linking
// across multiple TUs is fine.

inline void instantiate_pair_flow(TraceFlowAccessExec* exec) {
    auto pipeline = flow(exec)
        .for_each(FanOut{})
        .transform(MakeInputDual{})
        .transform(PairThrough{})
        .filter(PairFilter{})
        .reduce(ReducerWrapper<PairReducer>{});
    (void)pipeline.finalize_with_result();  // forces type tracing
}

inline void instantiate_triple_flow(TraceFlowAccessExec* exec) {
    auto pipeline = flow(exec)
        .for_each(FanOut{})
        .transform(MakeInputTriple{})
        .transform(TripleThrough{})
        .filter(TripleFilter{})
        .reduce(ReducerWrapper<TripleReducer>{});
    (void)pipeline.finalize_with_result();
}

// ─── The regression check: namespace-scope assertions AFTER the flow
//     instantiations. This is variant F from the bisect repro — the
//     only variant that failed pre-fix. If anything in andes regresses
//     to a layout where touching the same CudaTuple specialisation
//     after a flow instantiation re-runs the access check, this file
//     stops compiling.
static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t>>,
              "regression: CudaTuple<int,int> not recognised by trait");
static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t, int32_t>>,
              "regression: CudaTuple<int,int,int> not recognised");
static_assert(andes::is_first_field_decomposable_v<CudaTuple<int32_t, int32_t>>,
              "regression: 2-tuple should take fast first-writer path");
static_assert(andes::is_first_field_decomposable_v<CudaTuple<int32_t, int32_t, int32_t>>,
              "regression: 3-tuple should take fast first-writer path");

// Also exercise the scalar/arithmetic and aggregate arms of
// first_field_of — these don't trip the original bug but keep the
// predicate coverage in one place so a future refactor sees them all.
static_assert(andes::is_first_field_decomposable_v<int>);
static_assert(andes::is_first_field_decomposable_v<uint64_t>);
static_assert(andes::is_first_field_decomposable_v<float>);

struct PlainPair { int a; int b; };
static_assert(std::is_aggregate_v<PlainPair>);
static_assert(andes::aggregate_field_count_v<PlainPair> == 2);
static_assert(andes::is_first_field_decomposable_v<PlainPair>);

struct NineField { int a, b, c, d, e, f, g, h, i; };
static_assert(andes::aggregate_field_count_v<NineField> == 0,
              "field-count probe must report 0 for >8-field aggregates");
static_assert(!andes::is_first_field_decomposable_v<NineField>);

class NotAggregate {
public:
    __host__ __device__ NotAggregate() : v(0) {}
    int v;
};
static_assert(!std::is_aggregate_v<NotAggregate>);
static_assert(!andes::is_first_field_decomposable_v<NotAggregate>);

// ─── ctx.subtask() scoping ────────────────────────────────────────────
// subtask() is the only operation gated by context type. The real
// implementations live on RecurseContext; TaskPathContext carries a
// pair of stub overloads whose bodies static_assert with a helpful
// message ("ctx.subtask(...) can only be called from inside a
// .recurse() functor"). When a user calls ctx.subtask() outside
// .recurse(), the function is odr-used, its body is instantiated, and
// the assertion fires.
//
// What we test here:
//   - RecurseContext exposes subtask (positive guarantee). If the
//     wrapping in task.cuh / recurse_task.cuh regresses, RecurseContext
//     won't have its own subtask, the user's call would route to
//     TaskPathContext's stub, and the assertion would fire — but only
//     at runtime build-time. Asserting membership at the type level
//     surfaces that failure here instead.
//
//   - We can't usefully assert "TaskPathContext does NOT have subtask"
//     anymore because the static-assert stub gives the method a
//     declared signature; the void_t probe (decltype, unevaluated)
//     doesn't odr-use the body, so the trait would report it present.
//     The negative regression is instead enforced by the user-facing
//     assertion message at call sites — see TaskPathContext::subtask
//     in task_path.cuh.
namespace subtask_membership {
    template<typename C, typename = void>
    struct has_subtask : std::false_type {};

    struct probe_fn {
        __device__ void operator()(int) const {}
    };

    template<typename C>
    struct has_subtask<C, std::void_t<
        decltype(std::declval<C&>().subtask(
            std::declval<probe_fn>(),
            std::declval<int>()))
    >> : std::true_type {};

    struct StubFlowTask {
        static constexpr uint32_t block_size = 1;
        static constexpr size_t   task_index = 0;
        using task_path_type     = void;
        using initial_args_tuple = andes::CudaTuple<>;
    };

    using PathT = andes::TaskPath<andes::flow<TraceFlowAccessExec>, TraceFlowAccessExec>;
    using RCtx  = typename PathT::template RecurseContext<StubFlowTask>;

    static_assert(has_subtask<RCtx>::value,
        "RecurseContext must expose subtask() — did the recurse-context "
        "wrapping in task.cuh / recurse_task.cuh regress?");
}

} // namespace traceflow_access_check

int test_traceflow_access_compiles() {
    // Whole test is compile-time. If we reached this point the build
    // already validated the access pattern. The host-side body never
    // touches the device executor or anything else.
    //
    // One token CUDA call so compute-sanitizer doesn't exit non-zero
    // with "Target application terminated before first instrumented API
    // call" — that message makes run_tests.sh flag this binary as
    // FAILED even though the gtest itself passes. cudaFree(nullptr) is
    // the canonical no-op CUDA call (always returns cudaSuccess).
    cudaFree(nullptr);
    return TEST_SUCCESS;
}
