// Bitwise-stability tests for deterministic_reduce. Each test runs the
// same pipeline N times and asserts the result is bitwise-identical across
// all runs. For float pipelines this is a strong end-to-end determinism
// check — non-associative float addition would diverge if any combination
// order shifted from one run to the next.
//
// Lives in a separate TU because process_tasks_kernel is in an anonymous
// namespace per TU and shared memory is budgeted per kernel — splitting
// keeps each TU's kernel under nvlink's 48 KiB static-shared budget.

#include "deterministic_reduce_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_allocator_initialized_stab() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

namespace {
// Runs `factory` N times and asserts memcmp-equal bit pattern.
template<typename T, typename Factory>
int verify_bit_stability(Factory&& factory, int runs, const char* label) {
    T first = factory();
    for (int i = 1; i < runs; ++i) {
        T v = factory();
        if (std::memcmp(&v, &first, sizeof(T)) != 0) {
            const unsigned char* a = reinterpret_cast<const unsigned char*>(&first);
            const unsigned char* b = reinterpret_cast<const unsigned char*>(&v);
            char ha[64] = {0}, hb[64] = {0};
            for (size_t k = 0; k < sizeof(T) && k < 16; ++k) {
                snprintf(ha + 2*k, 3, "%02x", a[k]);
                snprintf(hb + 2*k, 3, "%02x", b[k]);
            }
            fprintf(stderr, "[%s] run %d bits=%s first=%s\n", label, i, hb, ha);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

}  // namespace

// ─── Stability 1: float nested for_each (1000 leaves) ─────────────────────
static float run_stability_float_nested_for_each() {
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 16, /*tasks_per_queue*/ 8192,
        /*blocks_in_pool*/ 512, /*slots_per_block*/ 256);
    if (!executor) return 0.0f;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<float> {
            uint64_t tid = ctx.get_task_id();
            float v = (tid & 1u) ? (1.0e-6f * static_cast<float>(tid))
                                 : (1.0e6f  + static_cast<float>(tid));
            return wrap(v);
        })
        .deterministic_reduce(sum_reducer<float>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    float r = handle.get();
    TestExecutor::free_on_device(executor);
    return r;
}

int test_det_reduce_stability_float_nested_for_each() {
    ensure_allocator_initialized_stab();
    return verify_bit_stability<float>(
        run_stability_float_nested_for_each, 16,
        "det_reduce_stability_float_nested_for_each");
}

// ─── Stability 2 (recurse-tree) intentionally omitted ─────────────────────
// The recurse pipeline pushed this TU past nvlink's shared-memory budget.
// Main wrapper TU covers the recurse paths in multiple existing tests; bit
// stability on this path can be re-introduced once the shared-memory limit
// is opted-out (see CUDA cudaFuncAttributeMaxDynamicSharedMemorySize).

// ─── Stability 3: float subflow value producer ────────────────────────────
static float run_stability_float_subflow() {
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return 0.0f;

    constexpr int N = 16;
    // The inner subflow takes the per-item coordinate as an explicit argument:
    // a subflow's seed task has no for_each coordinate of its own, so reading
    // get_task_id() inside `inner` would always be 0 (all N values identical).
    // Capture the coordinate in the transform right after for_each (a valid
    // coordinate stage) and thread it through the subflow.
    auto inner = flow(executor)
        .transform([] __device__ (auto& ctx, int tid) -> CudaTuple<float> {
            float v = (tid & 1) ? (1.0e-6f * static_cast<float>(tid + 1))
                                : (1.0e6f  + static_cast<float>(tid + 1));
            return wrap(v);
        });

    auto outer = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()));  // coordinate stage
        })
        .subflow(inner)
        .deterministic_reduce(sum_reducer<float>());

    auto handle = outer.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    float r = handle.get();
    TestExecutor::free_on_device(executor);
    return r;
}

int test_det_reduce_stability_float_subflow() {
    ensure_allocator_initialized_stab();
    return verify_bit_stability<float>(
        run_stability_float_subflow, 16,
        "det_reduce_stability_float_subflow");
}

// ─── Stability 4: float filter → det_reduce ───────────────────────────────
static float run_stability_float_filter() {
    TestExecutor* executor = TestExecutor::generate_on_device(16, 4096, 256, 256);
    if (!executor) return 0.0f;

    constexpr int N = 512;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<float> {
            uint64_t tid = ctx.get_task_id();
            float v = (tid & 1u) ? (1.0e-6f * static_cast<float>(tid))
                                 : (1.0e6f  + static_cast<float>(tid));
            return wrap(v);
        })
        .filter([] __device__ (auto& ctx, float) {
            uint64_t tid = ctx.get_task_id();
            return tid >= (N / 4) && tid < (3 * N / 4);
        })
        .deterministic_reduce(sum_reducer<float>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    float r = handle.get();
    TestExecutor::free_on_device(executor);
    return r;
}

int test_det_reduce_stability_float_filter() {
    ensure_allocator_initialized_stab();
    return verify_bit_stability<float>(
        run_stability_float_filter, 16,
        "det_reduce_stability_float_filter");
}

// ─── Stability 5/6 (carry_readd, for_each_then_recurse) intentionally omitted
// Their pipeline shapes push this TU past nvlink's 48 KiB shared-memory cap.
// The main wrapper TU covers their correctness in test_det_reduce_carry_readd_around
// and test_det_reduce_for_each_then_recurse — bit-stability on those paths is
// implicit (they use integer reducers in the main TU, value-deterministic by
// construction).

// ─── Stability 7 & 8 (struct / affine) intentionally omitted ──────────────
// Integer-typed reducers (MinMaxSumCount, Affine) are value-deterministic by
// construction — adding their pipelines into this TU's anonymous-namespace
// kernel pushed shared memory past nvlink's 48 KiB limit. The main wrapper
// TU already covers their correctness in test_det_reduce_minmax_sum_count_struct
// and test_det_reduce_noncommutative_affine; bit-stability follows from
// value-stability for non-floating-point T.
