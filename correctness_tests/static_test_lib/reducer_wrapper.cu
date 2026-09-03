// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "reducer_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include "gallatin_allocator_inst.h"
#include <andes/operations/reducer_wrapper.cuh>
#include <gpu_error/progress_bar.cuh>
#include <stdio.h>
#include <cstdlib>
#include <limits>
#include <tuple>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static void ensure_reducer_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL*1024*1024*1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

struct GenerateRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int start) const {
        return DIMS<1>(10);
    }
};

struct GetTid {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int start) const {
        return wrap(ctx.get_task_id() + 1);
    }
};

struct GetTidUint32 {
    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t start) const {
        return wrap((uint32_t)(ctx.get_task_id() + 1));
    }
};

struct GetTidUint64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t start) const {
        return wrap((uint64_t)(ctx.get_task_id() + 1));
    }
};

// Sum reducers (modern interface: identity + combine + commit).
struct SumReducerInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

struct SumReducerUint32 {
    __host__ __device__ static uint32_t identity() { return 0; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a + b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicAdd(acc, v); }
};

struct SumReducerUint64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd((unsigned long long*)acc, (unsigned long long)v);
    }
};

// Min reducers.
struct MinReducerInt {
    __host__ __device__ static int identity() { return INT_MAX; }
    __device__ static int combine(int a, int b) { return a < b ? a : b; }
    __device__ static void commit(int* acc, int v) { atomicMin(acc, v); }
};

struct MinReducerUint32 {
    __host__ __device__ static uint32_t identity() { return UINT32_MAX; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicMin(acc, v); }
};

// Max reducers.
struct MaxReducerInt {
    __host__ __device__ static int identity() { return INT_MIN; }
    __device__ static int combine(int a, int b) { return a > b ? a : b; }
    __device__ static void commit(int* acc, int v) { atomicMax(acc, v); }
};

struct MaxReducerUint64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a > b ? a : b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicMax((unsigned long long*)acc, (unsigned long long)v);
    }
};

// Large fan-out for the typed_reduce_kernel coverage test: > ExecutorBlockSize
// (256) elements so the reduce task is dispatched via the single-task fast path
// (typed_reduce_kernel) rather than the small-reduce slow path. Each element
// contributes 1, so the sum equals the element count regardless of ordering.
struct GenerateLargeRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, uint64_t start) const { return DIMS<1>(100000); }
};
struct GetOneU64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t start) const { return wrap((uint64_t)1); }
};

// Transform each of the N for_each children to its 0-based index (get_task_id()
// is the child index, as the small-N sum/min tests above rely on). Gives a
// range [0, N) so min/max/sum have known closed-form answers through the typed
// reduce path.
struct GetTidValU64 {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t start) const {
        return wrap((uint64_t)ctx.get_task_id());
    }
};
struct GetOneFloat {
    template<typename Ctx>
    __device__ CudaTuple<float> operator()(Ctx& ctx, uint64_t start) const { return wrap(1.0f); }
};

struct MinReducerU64 {
    __host__ __device__ static uint64_t identity() { return UINT64_MAX; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a < b ? a : b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicMin((unsigned long long*)acc, (unsigned long long)v);
    }
};
struct SumReducerFloat {
    __host__ __device__ static float identity() { return 0.0f; }
    __device__ static float combine(float a, float b) { return a + b; }
    __device__ static void commit(float* acc, float v) { atomicAdd(acc, v); }
};

// Reduce 100000 elements (>> 256) through a transform->reduce chain, forcing the
// typed_reduce_kernel fast path. The existing reduce tests only reduce 10
// elements (below the threshold) and so never exercise the typed kernel; this
// guards it in CI. A regression in typed_reduce_kernel yields a wrong sum.
int test_large_reduce_typed_path() {
    ensure_reducer_allocator_initialized();

    // n_queues=20 => max_threads_per_task = 2^19 = 524288, covering the 100000-
    // thread reduce task's bucket (next_pow2_bit(100000)=17).
    const uint32_t n_queues = 20;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 64;
    const uint64_t slots_per_block = 256;

    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto main_flow = flow(executor)
        .for_each(GenerateLargeRange{})
        .transform(GetOneU64{})
        .reduce(ReducerWrapper<SumReducerUint64>{});

    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t value = handle.get();
    bool success = (value == 100000ULL);

    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// Shared large-N (>256) config so the reduce dispatches via typed_reduce_kernel.
// N=100000 values in range [0, N).
static constexpr uint64_t kTypedPathN = 100000;

int test_large_reduce_typed_min_u64() {
    ensure_reducer_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 100, 64, 256);
    if (executor == nullptr) return TEST_FAILURE;
    auto finalized = flow(executor)
        .for_each(GenerateLargeRange{})
        .transform(GetTidValU64{})
        .reduce(ReducerWrapper<MinReducerU64>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    bool success = (value == 0ULL);  // min of [0, N)
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_large_reduce_typed_max_u64() {
    ensure_reducer_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 100, 64, 256);
    if (executor == nullptr) return TEST_FAILURE;
    auto finalized = flow(executor)
        .for_each(GenerateLargeRange{})
        .transform(GetTidValU64{})
        .reduce(ReducerWrapper<MaxReducerUint64>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    bool success = (value == kTypedPathN - 1);  // max of [0, N) = N-1
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_large_reduce_typed_sum_u64_tids() {
    ensure_reducer_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 100, 64, 256);
    if (executor == nullptr) return TEST_FAILURE;
    auto finalized = flow(executor)
        .for_each(GenerateLargeRange{})
        .transform(GetTidValU64{})
        .reduce(ReducerWrapper<SumReducerUint64>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    uint64_t value = handle.get();
    // sum of [0, N) = N*(N-1)/2
    const uint64_t expected = kTypedPathN * (kTypedPathN - 1) / 2;
    bool success = (value == expected);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_large_reduce_typed_sum_float() {
    ensure_reducer_allocator_initialized();
    TestExecutor* executor = TestExecutor::generate_on_device(20, 100, 64, 256);
    if (executor == nullptr) return TEST_FAILURE;
    auto finalized = flow(executor)
        .for_each(GenerateLargeRange{})
        .transform(GetOneFloat{})
        .reduce(ReducerWrapper<SumReducerFloat>{})
        .finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    float value = handle.get();
    // Sum of N ones. N < 2^24, so every partial sum is exactly representable
    // and the result is order-independent — an exact float count.
    bool success = (fabsf(value - (float)kTypedPathN) < 0.5f);
    TestExecutor::free_on_device(executor);
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_simple_sum_reducer() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<SumReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_min_reducer_int() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<MinReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 1);  // Min of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_max_reducer_int() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTid{})
        .reduce(ReducerWrapper<MaxReducerInt>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    int value = result;
    
    bool success = (value == 10);  // Max of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_sum_reducer_uint32() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint32{})
        .reduce(ReducerWrapper<SumReducerUint32>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint32_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint32_t value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_sum_reducer_uint64() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint64{})
        .reduce(ReducerWrapper<SumReducerUint64>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t value = result;
    
    bool success = (value == 55);  // Sum of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_min_reducer_uint32() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint32{})
        .reduce(ReducerWrapper<MinReducerUint32>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint32_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint32_t value = result;
    
    bool success = (value == 1);  // Min of 1..10
    
    TestExecutor::free_on_device(executor);
    
    return success ? TEST_SUCCESS : TEST_FAILURE;
}

int test_max_reducer_uint64() {
    ensure_reducer_allocator_initialized();
    
    const uint32_t n_queues = 10;
    const uint32_t tasks_per_queue = 100;
    const uint64_t blocks_in_pool = 10;
    const uint64_t slots_per_block = 64;
    
    TestExecutor* executor = TestExecutor::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;
    
    auto main_flow = flow(executor)
        .for_each(GenerateRange{})
        .transform(GetTidUint64{})
        .reduce(ReducerWrapper<MaxReducerUint64>{});
    
    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit((uint64_t)0);
    
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result = handle.get();
    uint64_t value = result;

    bool success = (value == 10);  // Max of 1..10

    TestExecutor::free_on_device(executor);

    return success ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── Regression: bug #8 — illegal memory access / silent identity result
//     on non-trivial fan-out + multi-field reduce ───
// andes_fuzz/flow_harness regen campaign discovered cudaErrorIllegalAddress
// in submit_with_future_kernel on the shape:
//   for_each(N) -> transform(MakeInput) -> transform(UT) -> filter(UF) -> reduce(R)
// where the value carries multiple fields and the reducer does one
// atomicAdd per field. N≈150 reproduces deterministically.
//
// Root cause: REDUCE's first-writer check used `old_value == default_value()`
// across the WHOLE value. For an N-field reducer with N independent atomics,
// two threads can each win one field and lose the others, so neither thread
// sees the accumulator at full identity — NO thread calls try_finalize(),
// the future stays unfinalised, and the caller silently sees an identity
// result. Fix: compare only the FIRST FIELD via a variadic `first_field_of`
// helper that unpacks tuple elements through CudaTuple::apply(). The first
// atomic op serialises strictly per-address, so exactly one thread sees
// old_first == default_first regardless of how subsequent fields race.
//
// We exercise THREE shapes here:
//   1. PACKED N=2   — reducer.accumulate takes a single CudaTuple<int,int>
//                     arg; the wrapper packs the upstream scalars before
//                     calling. Note that andes flattens nested CudaTuples
//                     at every stage boundary (arg_pack.cuh:apply_flattened),
//                     so the upstream arg shape is identical to (2) — the
//                     two shapes differ only in the user reducer's signature.
//   2. DUAL VALUE   — reducer.accumulate takes two scalar args (int, int).
//                     Wrapper forwards verbatim.
//   3. TRIPLE VALUE — reducer.accumulate takes three scalar args
//                     (int, int, int). The load-bearing n-dim test:
//                     catches helpers that hard-code pair-shaped
//                     destructuring (the structured-binding ladder we
//                     wrote and discarded).

// Device-side instrumentation counters — declared up front so the
// operator structs below can reference them. Reset between iterations
// from the host. Diagnoses whether a wrong-result iter is "chain killed
// before reducer ran" (all counts at 0) vs "reducer ran but with no
// inputs" (upstream counts non-zero, reducer count at 0).
static __device__ uint32_t bug8_make_input_count = 0;
static __device__ uint32_t bug8_noop_count       = 0;
static __device__ uint32_t bug8_filter_count     = 0;
static __device__ uint32_t bug8_reducer_count    = 0;

struct Bug8FanOut {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t /*seed*/, uint32_t count) const {
        return DIMS<1>(count);
    }
};

// Shared 2-scalar upstream — both PACKED and DUAL reducers consume the
// same arg-pack shape (the flow flattens any inner CudaTuple before it
// reaches the reducer).
struct Bug8TwoMakeInput {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx& ctx, uint32_t seed, uint32_t /*count*/) const {
        atomicAdd(&bug8_make_input_count, 1u);
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(tid + (int32_t)seed, tid - (int32_t)seed);
    }
};

struct Bug8TwoNoOp {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t> operator()(Ctx&, int32_t a, int32_t b) const {
        atomicAdd(&bug8_noop_count, 1u);
        return wrap(a, b);
    }
};

struct Bug8TwoFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int32_t /*a*/, int32_t /*b*/) const {
        atomicAdd(&bug8_filter_count, 1u);
        return true;
    }
};

// ─── Shape 1: PACKED ─── accumulate takes a single CudaTuple value.
// ReducerWrapper packs the upstream scalars into a CudaTuple before
// calling, via the `if constexpr (requires ...)` fallback path.
struct Bug8PackedReducer {
    using value_type = CudaTuple<int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, value_type value) {
        atomicAdd(&bug8_reducer_count, 1u);
        int32_t old_a = atomicAdd(&acc->template get<0>(), value.template get<0>());
        int32_t old_b = atomicAdd(&acc->template get<1>(), value.template get<1>());
        return value_type{old_a, old_b};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0}; }
};

// ─── Shape 2: DUAL VALUE ─── accumulate takes scalar args directly.
struct Bug8DualReducer {
    using value_type = CudaTuple<int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, int32_t a_in, int32_t b_in) {
        atomicAdd(&bug8_reducer_count, 1u);
        int32_t old_a = atomicAdd(&acc->template get<0>(), a_in);
        int32_t old_b = atomicAdd(&acc->template get<1>(), b_in);
        return value_type{old_a, old_b};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0}; }
};

// ─── Shape 3: TRIPLE VALUE ─── value spread as three scalar args. The
// load-bearing test: confirms the variadic first_field_of scales past 2.
struct Bug8TripleMakeInput {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t, int32_t> operator()(Ctx& ctx, uint32_t seed, uint32_t /*count*/) const {
        atomicAdd(&bug8_make_input_count, 1u);
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(tid + (int32_t)seed,
                    tid - (int32_t)seed,
                    tid * 2 + (int32_t)seed);
    }
};

struct Bug8TripleNoOp {
    template<typename Ctx>
    __device__ CudaTuple<int32_t, int32_t, int32_t> operator()(Ctx&, int32_t a, int32_t b, int32_t c) const {
        atomicAdd(&bug8_noop_count, 1u);
        return wrap(a, b, c);
    }
};

struct Bug8TripleFilter {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int32_t /*a*/, int32_t /*b*/, int32_t /*c*/) const {
        atomicAdd(&bug8_filter_count, 1u);
        return true;
    }
};

struct Bug8TripleReducer {
    using value_type = CudaTuple<int32_t, int32_t, int32_t>;
    __device__ value_type accumulate(value_type* acc, int32_t a_in, int32_t b_in, int32_t c_in) {
        atomicAdd(&bug8_reducer_count, 1u);
        int32_t old_a = atomicAdd(&acc->template get<0>(), a_in);
        int32_t old_b = atomicAdd(&acc->template get<1>(), b_in);
        int32_t old_c = atomicAdd(&acc->template get<2>(), c_in);
        return value_type{old_a, old_b, old_c};
    }
    __host__ __device__ static value_type get_default() { return value_type{0, 0, 0}; }
};

int test_bug8_fanout_transform_filter_reduce() {
    ensure_reducer_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 32, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 1024, /*slots_per_block*/ 1024);
    if (executor == nullptr) return TEST_FAILURE;

    constexpr uint32_t seed  = 1;
    constexpr uint32_t count = 150;
    constexpr int kIters     = 200;

    int expected_a = 0, expected_b = 0, expected_c = 0;
    for (uint32_t i = 0; i < count; ++i) {
        expected_a += (int)i + (int)seed;
        expected_b += (int)i - (int)seed;
        expected_c += (int)i * 2 + (int)seed;
    }

    auto report_wrong = [](const char* shape, int iter,
                           int got_a, int got_b, int got_c,
                           int exp_a, int exp_b, int exp_c,
                           bool ready, bool skipped, uint32_t count_) {
        uint32_t hc_make = 0, hc_noop = 0, hc_filt = 0, hc_red = 0;
        cudaMemcpyFromSymbol(&hc_make, bug8_make_input_count, sizeof(uint32_t));
        cudaMemcpyFromSymbol(&hc_noop, bug8_noop_count,       sizeof(uint32_t));
        cudaMemcpyFromSymbol(&hc_filt, bug8_filter_count,     sizeof(uint32_t));
        cudaMemcpyFromSymbol(&hc_red,  bug8_reducer_count,    sizeof(uint32_t));
        fprintf(stderr,
                "bug8(%s): WRONG SUM on iter %d\n"
                "  got {%d,%d,%d}  expected {%d,%d,%d}\n"
                "  future: is_ready=%d  was_skipped=%d\n"
                "  counts: make_input=%u noop=%u filter=%u reducer=%u (expected each = %u)\n",
                shape, iter, got_a, got_b, got_c, exp_a, exp_b, exp_c,
                (int)ready, (int)skipped,
                hc_make, hc_noop, hc_filt, hc_red, count_);
    };

    // Shape 1: PACKED — reducer.accumulate takes a single CudaTuple arg
    {
        auto pipeline = flow(executor)
            .for_each(Bug8FanOut{})
            .transform(Bug8TwoMakeInput{})
            .transform(Bug8TwoNoOp{})
            .filter(Bug8TwoFilter{})
            .reduce(ReducerWrapper<Bug8PackedReducer>{});

        for (int iter = 0; iter < kIters; ++iter) {
            uint32_t zero = 0;
            cudaMemcpyToSymbol(bug8_make_input_count, &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_noop_count,       &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_filter_count,     &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_reducer_count,    &zero, sizeof(uint32_t));

            auto handle = pipeline.finalize_with_result().submit(seed, count);
            executor->launch_tasks();
            cudaDeviceSynchronize();

            if (cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
                fprintf(stderr, "bug8(packed): CUDA err iter %d: %s\n", iter, cudaGetErrorString(err));
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
            bool ready   = handle.is_ready();
            bool skipped = handle.was_skipped();
            // N-result handle.get() returns std::tuple<...> on the host side
            // (CudaTuple is unpacked at the kernel/host boundary).
            auto got = handle.get();
            int32_t got_a = std::get<0>(got);
            int32_t got_b = std::get<1>(got);
            if (got_a != expected_a || got_b != expected_b) {
                report_wrong("packed", iter, got_a, got_b, 0,
                             expected_a, expected_b, 0, ready, skipped, count);
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
        }
    }

    // Shape 2: DUAL VALUE — reducer.accumulate takes (int, int) scalar args
    {
        auto pipeline = flow(executor)
            .for_each(Bug8FanOut{})
            .transform(Bug8TwoMakeInput{})
            .transform(Bug8TwoNoOp{})
            .filter(Bug8TwoFilter{})
            .reduce(ReducerWrapper<Bug8DualReducer>{});

        for (int iter = 0; iter < kIters; ++iter) {
            uint32_t zero = 0;
            cudaMemcpyToSymbol(bug8_make_input_count, &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_noop_count,       &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_filter_count,     &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_reducer_count,    &zero, sizeof(uint32_t));

            auto handle = pipeline.finalize_with_result().submit(seed, count);
            executor->launch_tasks();
            cudaDeviceSynchronize();

            if (cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
                fprintf(stderr, "bug8(dual): CUDA err iter %d: %s\n", iter, cudaGetErrorString(err));
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
            bool ready   = handle.is_ready();
            bool skipped = handle.was_skipped();
            auto got = handle.get();  // std::tuple<int32_t, int32_t>
            int32_t got_a = std::get<0>(got);
            int32_t got_b = std::get<1>(got);
            if (got_a != expected_a || got_b != expected_b) {
                report_wrong("dual", iter, got_a, got_b, 0,
                             expected_a, expected_b, 0, ready, skipped, count);
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
        }
    }

    // Shape 3: TRIPLE VALUE — three scalar args (n-dim sanity check)
    {
        auto pipeline = flow(executor)
            .for_each(Bug8FanOut{})
            .transform(Bug8TripleMakeInput{})
            .transform(Bug8TripleNoOp{})
            .filter(Bug8TripleFilter{})
            .reduce(ReducerWrapper<Bug8TripleReducer>{});

        for (int iter = 0; iter < kIters; ++iter) {
            uint32_t zero = 0;
            cudaMemcpyToSymbol(bug8_make_input_count, &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_noop_count,       &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_filter_count,     &zero, sizeof(uint32_t));
            cudaMemcpyToSymbol(bug8_reducer_count,    &zero, sizeof(uint32_t));

            auto handle = pipeline.finalize_with_result().submit(seed, count);
            executor->launch_tasks();
            cudaDeviceSynchronize();

            if (cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
                fprintf(stderr, "bug8(triple): CUDA err iter %d: %s\n", iter, cudaGetErrorString(err));
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
            bool ready   = handle.is_ready();
            bool skipped = handle.was_skipped();
            auto got = handle.get();  // std::tuple<int32_t, int32_t, int32_t>
            int32_t got_a = std::get<0>(got);
            int32_t got_b = std::get<1>(got);
            int32_t got_c = std::get<2>(got);
            if (got_a != expected_a || got_b != expected_b || got_c != expected_c) {
                report_wrong("triple", iter, got_a, got_b, got_c,
                             expected_a, expected_b, expected_c, ready, skipped, count);
                TestExecutor::free_on_device(executor);
                return TEST_FAILURE;
            }
        }
    }

    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// ─── andes_fuzz bug #11 — racy SIGABRT during executor cleanup with legacy
//     reducer API ───
// Fuzzer reports SIGABRT at ~0.005% rate (~1 per 21k execs) in the
// `flow_harness_bare_reduce` shape — same flow as `flow_harness` but with
// a legacy `accumulate(Pair*, Pair)` / `get_default()` reducer instead of
// the fast-path `identity/combine/commit` API. The crash message itself
// is suppressed by AFL's fork-server child kill, so we only know "signal
// 6 after the cleanup-check print fires". Single-shot replay 0/50,
// short persistent-mode replay 0/66, compute-sanitizer clean.
//
// This test mirrors the harness shape with a plain-struct Pair (no
// CudaTuple) and runs ~50k sequential submits against the same executor
// to mimic the AFL persistent-loop pressure that surfaced the race. If
// the abort reproduces in-tree we have a deterministic hook; if it
// doesn't after the same exec count, the bug is environment-specific.
//
// The legacy path on a multi-field plain struct ALSO suffers the
// first-writer race that bug #8's fix only addresses for CudaTuple-typed
// reducers (`first_field_of` cannot decompose an opaque struct, so it
// falls back to whole-value compare). We track `was_skipped` and
// wrong-sum counts as diagnostic — they would be the bug #8 symptom for
// non-tuple value types, not bug #11's SIGABRT.

struct Bug11Pair {
    int32_t a;
    int32_t b;
    __host__ __device__ bool operator==(const Bug11Pair& o) const {
        return a == o.a && b == o.b;
    }
};

// Compile-time sanity that the REDUCE first-writer fast path actually
// activates for `Bug11Pair`. If this regresses (e.g. someone adds a
// non-trivial ctor that breaks the aggregate property), the field-count
// probe will return 0 and the runtime will silently fall back to the
// per-thread-atomicCAS slow path. Failing here is the loud signal.
static_assert(std::is_aggregate_v<Bug11Pair>,
              "Bug11Pair must stay a plain aggregate so first_field_of "
              "can decompose it via structured bindings");
static_assert(andes::aggregate_field_count_v<Bug11Pair> == 2,
              "aggregate_field_count_v<Bug11Pair> probe should find 2 fields");
static_assert(andes::is_first_field_decomposable_v<Bug11Pair>,
              "Bug11Pair must take the fast first-writer path "
              "(otherwise the REDUCE handler pays a per-block atomicCAS)");


struct Bug11FanOut {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t /*seed*/, uint32_t count) const {
        return DIMS<1>(count);
    }
};

struct Bug11MakeInput {
    template<typename Ctx>
    __device__ CudaTuple<Bug11Pair> operator()(Ctx& ctx, uint32_t seed, uint32_t /*count*/) const {
        int32_t tid = (int32_t)ctx.get_task_id();
        return wrap(Bug11Pair{tid + (int32_t)seed, tid - (int32_t)seed});
    }
};

struct Bug11Identity {
    template<typename Ctx>
    __device__ CudaTuple<Bug11Pair> operator()(Ctx&, Bug11Pair p) const {
        return wrap(p);
    }
};

struct Bug11Pass {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, Bug11Pair /*p*/) const {
        return true;
    }
};

// Legacy-API reducer — only `accumulate` + `get_default`, NO
// identity/combine/commit. Routes through ReducerWrapper's legacy branch
// and the standard process_tasks_kernel REDUCE handler (NOT the
// typed_reduce_kernel fast path).
struct Bug11LegacyPairSumReducer {
    __device__ Bug11Pair accumulate(Bug11Pair* acc, Bug11Pair value) {
        int32_t old_a = atomicAdd(&acc->a, value.a);
        int32_t old_b = atomicAdd(&acc->b, value.b);
        return Bug11Pair{old_a, old_b};
    }
    __host__ __device__ static Bug11Pair get_default() {
        return Bug11Pair{0, 0};
    }
};

int test_bug11_legacy_reducer_stress() {
    ensure_reducer_allocator_initialized();

    // Compile-time coverage of every first_field_of `if constexpr` arm.
    // Function-scope is fine — the NVCC two-phase-lookup bug that used to
    // require this scoping was fixed by making TraceFlowTypes' helpers
    // public (finalized_flow.cuh).
    {
        // Scalar arithmetic path
        static_assert(andes::is_first_field_decomposable_v<int>,
                      "int must take the fast path");
        static_assert(andes::is_first_field_decomposable_v<uint64_t>,
                      "uint64_t must take the fast path");

        // CudaTuple path
        static_assert(andes::is_cuda_tuple_v<CudaTuple<int32_t, int32_t>>);
        static_assert(andes::is_first_field_decomposable_v<CudaTuple<int32_t, int32_t>>);

        // Aggregate paths with various field counts
        struct OneFieldAgg   { int a; };
        struct ThreeFieldAgg { int a; int b; int c; };
        struct EightFieldAgg { int a, b, c, d, e, f, g, h; };
        struct NineFieldAgg  { int a, b, c, d, e, f, g, h, i; };

        static_assert(andes::aggregate_field_count_v<OneFieldAgg>   == 1);
        static_assert(andes::aggregate_field_count_v<ThreeFieldAgg> == 3);
        static_assert(andes::aggregate_field_count_v<EightFieldAgg> == 8);
        static_assert(andes::is_first_field_decomposable_v<OneFieldAgg>);
        static_assert(andes::is_first_field_decomposable_v<ThreeFieldAgg>);
        static_assert(andes::is_first_field_decomposable_v<EightFieldAgg>);

        // > 8 fields: probe's "N+1 must fail" clause must return 0 so
        // the runtime takes the slow path. Over-estimating (returning 8
        // when N=9) would cause `auto [a..h]=v` to fail at instantiation
        // time on a 9-field struct.
        static_assert(andes::aggregate_field_count_v<NineFieldAgg> == 0,
                      "9-field aggregate must report 0 (over-cap)");
        static_assert(!andes::is_first_field_decomposable_v<NineFieldAgg>);

        // Non-aggregate class (user-declared ctor) must NOT be marked
        // decomposable — slow path.
        struct NotAggregate {
            __host__ __device__ NotAggregate() : v(0) {}
            int v;
        };
        static_assert(!std::is_aggregate_v<NotAggregate>);
        static_assert(!andes::is_first_field_decomposable_v<NotAggregate>);
    }

    TestExecutor* executor = TestExecutor::generate_on_device(
        /*n_queues*/ 32, /*tasks_per_queue*/ 4096,
        /*blocks_in_pool*/ 1024, /*slots_per_block*/ 1024);
    if (executor == nullptr) return TEST_FAILURE;

    constexpr uint32_t seed  = 1;
    constexpr uint32_t count = 150;
    // 200k iters @ ~0.3 ms each ≈ 60 s wall. Matches the fuzzer's
    // 187k-exec budget that surfaced 9 SIGABRTs at ~0.005% rate, so if
    // the bug is reproducible in-tree with the same flow shape and
    // reducer API we should see at least a handful of failures here.
    //
    // Under compute-sanitizer per-iter cost balloons by ~30x, which
    // pushes 200k past the SLURM 2-hour limit on the H200 sanitizer
    // pass. run_tests.sh exports ANDES_SANITIZER=1 ahead of
    // compute-sanitizer; honor it by dropping to 1k iters there.
    // 1k under memcheck is still enough to catch a "1 in 200k"-class
    // race on a reasonable cadence over repeated CI runs.
    const int kIters = (std::getenv("ANDES_SANITIZER") != nullptr) ? 1000 : 200000;

    int expected_a = 0, expected_b = 0;
    for (uint32_t i = 0; i < count; ++i) {
        expected_a += (int)i + (int)seed;
        expected_b += (int)i - (int)seed;
    }

    auto pipeline_template = flow(executor)
        .for_each(Bug11FanOut{})
        .transform(Bug11MakeInput{})
        .transform(Bug11Identity{})
        .filter(Bug11Pass{})
        .reduce(ReducerWrapper<Bug11LegacyPairSumReducer>{});

    int skipped_count    = 0;
    int wrong_sum_count  = 0;
    cudaError_t last_err = cudaSuccess;

    // 200k-iter stress run is slow under Debug + sanitizer — emit a
    // 1%-granularity progress bar so a stuck test is distinguishable
    // from a running one. progress_bar's destructor adds the final
    // newline so the next stderr line isn't clobbered.
    gpu_error::progress_bar bar("bug11 stress", (uint64_t)kIters, 0.01);

    for (int iter = 0; iter < kIters; ++iter) {
        auto handle = pipeline_template.finalize_with_result().submit(seed, count);
        executor->launch_tasks();
        cudaDeviceSynchronize();

        last_err = cudaGetLastError();
        if (last_err != cudaSuccess) {
            fprintf(stderr, "bug11: CUDA error on iter %d: %s\n",
                    iter, cudaGetErrorString(last_err));
            TestExecutor::free_on_device(executor);
            return TEST_FAILURE;
        }

        bool       skipped = handle.was_skipped();
        Bug11Pair  got     = handle.get();

        if (skipped) ++skipped_count;
        if (got.a != expected_a || got.b != expected_b) ++wrong_sum_count;

        bar.increment();
    }

    fprintf(stderr,
            "bug11 stress: %d iters | skipped=%d wrong_sum=%d (rates %.4f%% / %.4f%%)\n",
            kIters, skipped_count, wrong_sum_count,
            100.0 * skipped_count / kIters,
            100.0 * wrong_sum_count / kIters);

    TestExecutor::free_on_device(executor);

    // Originally we only required "no SIGABRT" (bug #11's misdiagnosed
    // symptom). The narrowed v8.1 fuzzer report — and our own stress
    // run before the fix — confirmed the real failure is a wrong-sum
    // from the first-writer race on a plain user struct (bug #8 class).
    // With the slow-path try_finalize() fallback for non-decomposable
    // value types, EVERY iter must yield the correct sum with a ready
    // (non-skipped) future. Any non-zero count here is a regression.
    return (skipped_count == 0 && wrong_sum_count == 0)
        ? TEST_SUCCESS
        : TEST_FAILURE;
}

// ─── Pipe-syntax sanity ────────────────────────────────────────────────
// Same flow shape as test_simple_sum_reducer, but built via the `|`
// operator instead of method chaining. Verifies that:
//   - andes::for_each / andes::transform / andes::reduce free functions
//     produce pipe-able builders.
//   - operator|(flow, builder) composes them into the same flow type
//     the method chain produces (identical sum result).
// If the pipe machinery regresses, this is the regression signal.
int test_pipe_syntax_sum_reducer() {
    ensure_reducer_allocator_initialized();

    TestExecutor* executor = TestExecutor::generate_on_device(10, 100, 10, 64);
    if (executor == nullptr) return TEST_FAILURE;

    // Pipe form. The free-function pipe builders live in andes::ops (the
    // member for_each/transform/reduce on the flow type would otherwise shadow
    // them); qualify with andes::ops:: to pick the builder overloads.
    auto piped = flow(executor)
               | andes::ops::for_each(GenerateRange{})
               | andes::ops::transform(GetTid{})
               | andes::ops::reduce(ReducerWrapper<SumReducerInt>{});

    auto handle = piped.finalize_with_result().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int value = handle.get();
    TestExecutor::free_on_device(executor);

    // Sum of 1..10 — same expectation as the method-chained variant.
    return (value == 55) ? TEST_SUCCESS : TEST_FAILURE;
}
