// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "lambda_reducer_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static void ensure_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ─── Helper: run a flow that emits 1..N as T and reduces with the given reducer
template<typename T, typename Reducer, int N = 10>
static int run_sum_1_to_N(Reducer reducer, T expected) {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<T> {
            return wrap(static_cast<T>(ctx.get_task_id() + 1));
        })
        .reduce(reducer);

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    T value = result;

    TestExecutor::free_on_device(executor);
    return (value == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// Float test needs an epsilon comparison rather than ==.
static int run_sum_1_to_N_float(float expected) {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<float> {
            return wrap(static_cast<float>(ctx.get_task_id() + 1));
        })
        .reduce(sum_reducer<float>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    float value = result;

    TestExecutor::free_on_device(executor);
    bool ok = (value > expected - 0.01f) && (value < expected + 0.01f);
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── Convenience helpers: sum_reducer ─────────────────────────────────────
int test_sum_reducer_int()    { return run_sum_1_to_N<int>     (sum_reducer<int>(),     55);    }
int test_sum_reducer_uint32() { return run_sum_1_to_N<uint32_t>(sum_reducer<uint32_t>(),55u);   }
int test_sum_reducer_uint64() { return run_sum_1_to_N<uint64_t>(sum_reducer<uint64_t>(),55ull); }
int test_sum_reducer_float()  { return run_sum_1_to_N_float(55.0f); }

// ─── Convenience helpers: max / min ───────────────────────────────────────
int test_max_reducer_int()    { return run_sum_1_to_N<int>     (max_reducer<int>(),     10);  }
int test_max_reducer_uint32() { return run_sum_1_to_N<uint32_t>(max_reducer<uint32_t>(),10u); }
int test_min_reducer_int()    { return run_sum_1_to_N<int>     (min_reducer<int>(),     1);   }
int test_min_reducer_uint32() { return run_sum_1_to_N<uint32_t>(min_reducer<uint32_t>(),1u);  }

// ─── Bitwise reducers ─────────────────────────────────────────────────────
int test_bitwise_or_reducer() {
    // OR of 1..10: high bits set as 4 (0b0100), 8 (0b1000) appear -> 0b1111 = 15
    return run_sum_1_to_N<uint32_t>(bitwise_or_reducer<uint32_t>(), 15u);
}

int test_bitwise_and_reducer() {
    // 5 & 6 & 7 & 8 = 0
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(4); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint32_t> {
            return wrap(static_cast<uint32_t>(ctx.get_task_id() + 5));
        })
        .reduce(bitwise_and_reducer<uint32_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    uint32_t value = result;
    TestExecutor::free_on_device(executor);
    return (value == 0u) ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── make_reducer (custom callables) ──────────────────────────────────────
// make_reducer requires DEFAULT-CONSTRUCTIBLE callables. Extended __device__
// lambdas in nvcc are NOT default-constructible (this is an nvcc limitation,
// not a C++ one), so users must pass named captureless functor structs.
namespace {
struct CustomIdentity { __host__ __device__ int operator()() const { return 0; } };
struct CustomCombine  { __host__ __device__ int operator()(int a, int b) const { return a + b; } };
struct CustomCommit   { __device__         void operator()(int* p, int v) const { atomicAdd(p, v); } };
}

int test_make_reducer_custom_sum() {
    auto r = make_reducer(CustomIdentity{}, CustomCombine{}, CustomCommit{});
    return run_sum_1_to_N<int>(r, 55);
}

int test_make_reducer_signed_min_with_negatives() {
    // Min over { -3, -2, -1, 0, 1, 2, 3, 4, 5, 6 } = -3
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id()) - 3);
        })
        .reduce(min_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    return (value == -3) ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── Edge cases ───────────────────────────────────────────────────────────
int test_lambda_reducer_single_element() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(1); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> { return wrap(42); })
        .reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    return (value == 42) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_lambda_reducer_large_n() {
    // Large-N case to verify tree reduction across many blocks.
    // Executor pool sized to hold the workload comfortably.
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/        32,
        /*tasks_per_queue*/ 10000000,
        /*blocks_in_pool*/  100000,
        /*slots_per_block*/ 1024);
    if (!executor) return TEST_FAILURE;

    constexpr int N = 1000000;
    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<uint64_t> {
            return wrap(static_cast<uint64_t>(1));
        })
        .reduce(sum_reducer<uint64_t>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    uint64_t value = result;
    TestExecutor::free_on_device(executor);
    return (value == static_cast<uint64_t>(N)) ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── Composition with op().block_range() ──────────────────────────────────
int test_lambda_reducer_with_block_range() {
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id() + 1));
        })
        .reduce(op(sum_reducer<int>()).block_range<32, 256>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── End-to-end lambda pipeline ───────────────────────────────────────────
int test_lambda_full_pipeline() {
    // for_each + transform + filter + reduce — every step a lambda.
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) -> CudaTuple<int> {
            return wrap(static_cast<int>(ctx.get_task_id() + 1));
        })
        .filter([] __device__ (auto& ctx, int x) { return (x & 1) == 0; })  // keep evens
        .reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    // evens in 1..10: 2+4+6+8+10 = 30
    return (value == 30) ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── Auto-wrap: transforms can return raw scalars ─────────────────────────
int test_transform_returns_raw_scalar() {
    // Transform returns `int` (NOT wrapped in CudaTuple). The lambda_holder's
    // result_type_with_args promotes it to CudaTuple<int> automatically,
    // matching apply()'s runtime auto-wrap.
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each ([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) {
            return static_cast<int>(ctx.get_task_id()) + 1;   // raw int — no wrap()
        })
        .reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_transform_returns_explicit_tuple_still_works() {
    // Backwards-compat: explicit wrap() must continue to work alongside auto-wrap.
    ensure_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(10, 1000, 100, 64);
    if (!executor) return TEST_FAILURE;

    auto pipeline = flow(executor)
        .for_each ([] __device__ (auto& ctx, int) { return DIMS<1>(10); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .reduce(sum_reducer<int>());

    auto handle = pipeline.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);
    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}
