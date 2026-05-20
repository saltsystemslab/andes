// Minimal reproducer for the "TraceFlowTypes::NextContext is private"
// instantiation quirk.
//
// Symptom: a static_assert at namespace OR function scope that mentions
// `CudaTuple<int32_t, int32_t>` causes a build error referencing the
// FULL flow chain instantiated nearby, even though the static_assert
// itself doesn't reference any flow types.
//
// Compile against the same headers / flags as the failing test build:
//   nvcc -arch=sm_120 -std=c++20 -rdc=true --extended-lambda \
//        --expt-relaxed-constexpr -O2 -I include -I gpu_error/include \
//        -I <gallatin>/include debug/cudatuple_static_assert_repro.cu
//
// We toggle preprocessor flags to bisect what specifically triggers it.
//
//   BISECT_STATIC_ASSERT  — include the offending static_assert
//   BISECT_FLOW_TEST      — include a Bug8-shaped flow with CudaTuple reducer
//   BISECT_SEPARATE_TU    — split into a "no flow" variant (separate compile)

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>

#include <cstdio>
#include <cstdint>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// ─── A CudaTuple-valued reducer matching Bug8PackedReducer shape ─────
struct ReproPackedReducer {
    using value_type = CudaTuple<int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, value_type value) {
        int32_t old_a = atomicAdd(&acc->template get<0>(), value.template get<0>());
        int32_t old_b = atomicAdd(&acc->template get<1>(), value.template get<1>());
        return value_type{old_a, old_b};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0}; }
};

struct ReproFanOut {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t /*seed*/, uint32_t count) const {
        return DIMS<1>(count);
    }
};
struct ReproMakeInput {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx& ctx, uint32_t seed, uint32_t) const {
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(tid + (int32_t)seed, tid - (int32_t)seed);
    }
};
struct ReproNoOp {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx&, int32_t a, int32_t b) const {
        return wrap(a, b);
    }
};
struct ReproFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int32_t, int32_t) const { return true; }
};

// ─── Knob 1: the static_assert that allegedly triggers the issue ─────
#ifdef BISECT_STATIC_ASSERT_NAMESPACE
static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t>>);
#endif

// ─── Knob 2: a Bug8-shaped flow that instantiates TraceFlowTypes ─────
#ifdef BISECT_FLOW_TEST
__host__ int run_repro_flow() {
    TestExecutor* executor = TestExecutor::generate_on_device(32, 4096, 1024, 1024);
    if (!executor) return 1;

    auto pipeline = flow(executor)
        .for_each(ReproFanOut{})
        .transform(ReproMakeInput{})
        .transform(ReproNoOp{})
        .filter(ReproFilter{})
        .reduce(ReducerWrapper<ReproPackedReducer>{});

#  ifdef BISECT_STATIC_ASSERT_FUNCTION
    // Inside-function variant of the static_assert (per the bug11 test
    // commit notes).
    static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t>>);
#  endif

    auto handle = pipeline.finalize_with_result().submit(uint32_t{1}, uint32_t{150});
    executor->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();
    return 0;
}
#endif

#ifdef BISECT_STATIC_ASSERT_AFTER_FUNCTION
// Same static_assert but placed AFTER the flow function definition.
static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t>>);
#endif

int main() {
#ifdef BISECT_FLOW_TEST
    return run_repro_flow();
#else
    return 0;
#endif
}
