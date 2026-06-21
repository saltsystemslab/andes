// Phase 1 monad-aware Flow correctness tests.
//
// Validates the integration end-to-end on real Andes machinery:
//   - flow input as Maybe<int>
//   - .transform() with a user functor taking the unwrapped type (int)
//   - implicit lift via the new lambda_holder dispatch in flow.cuh / task.cuh
//   - .unwrap_present() exit operator dropping empties

#include "monad_flow_wrapper.h"

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/monad_traits.cuh>
#include "gallatin_allocator_inst.h"

#include <andes/utils/dims.cuh>

#include <chrono>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

inline void ensure_allocator_monad_flow() {
    static bool allocator_initialized = false;
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
}

// User functor that operates on the UNWRAPPED value. The lambda_holder's
// monadic dispatch lifts this automatically when the chain delivers a
// Maybe<int> — the lambda never sees the wrapper.
struct DoubleIt {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

// Writes the value to a global counter so the test can observe it from host
// after launch_tasks() drains.
struct CounterWrite {
    int* counter;
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        #ifdef __CUDA_ARCH__
        atomicAdd(counter, x);
        #endif
        return wrap(x);
    }
};

// Filter predicate against the unwrapped value. Used by the FILTER lift path.
struct PositivePred {
    template<typename Context>
    __host__ __device__ bool operator()(Context& ctx, int x) const {
        return x > 0;
    }
};

// Bind-style transform: returns `Maybe<int>` directly. The dispatch must
// detect this and pass it through (no double-wrap). Returns empty when the
// input is non-positive, otherwise doubles the value.
struct BindDoubleIfPositive {
    template<typename Context>
    __host__ __device__ Maybe<int> operator()(Context& ctx, int x) const {
        if (x <= 0) return Maybe<int>{};
        return Maybe<int>{x * 2};
    }
};

namespace {

int run_pipeline(Maybe<int> input, int& out_counter_value) {
    ensure_allocator_monad_flow();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return TEST_FAILURE;
    }

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    // The chain: Maybe<int> → transform (lifted, sees int) → unwrap_present
    //          → transform (plain, sees int, writes counter).
    auto test_flow = flow(executor)
        .transform(DoubleIt{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_counter);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter_value = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_transform_present() {
    int counter = -1;
    if (run_pipeline(Maybe<int>{5}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // Expected: 5 * 2 = 10 was written to the counter.
    if (counter != 10) {
        printf("[monad_present] expected counter=10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_transform_empty() {
    int counter = -1;
    if (run_pipeline(Maybe<int>{}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // Empty Maybe is dropped at unwrap_present; counter stays at 0.
    if (counter != 0) {
        printf("[monad_empty] expected counter=0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

namespace {

// Same plumbing as run_pipeline but with a filter between transform and
// unwrap_present. Filter predicate is PositivePred (lifted: drops empties
// AND drops present-and-non-positive values).
int run_filter_pipeline(Maybe<int> input, int& out_counter_value) {
    ensure_allocator_monad_flow();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .transform(DoubleIt{})
        .filter(PositivePred{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_counter);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter_value = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Bind-style: the middle transform itself returns Maybe<int>. The lift must
// detect this and avoid double-wrapping. The chain still produces Maybe<int>
// at the unwrap_present boundary.
int run_bind_pipeline(Maybe<int> input, int& out_counter_value) {
    ensure_allocator_monad_flow();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .transform(BindDoubleIfPositive{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_counter);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter_value = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_filter_pred_true() {
    int counter = -1;
    // 5 doubled = 10, pred (>0) passes, unwrap, counter += 10.
    if (run_filter_pipeline(Maybe<int>{5}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 10) {
        printf("[filter_true] expected counter=10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_filter_pred_false() {
    int counter = -1;
    // -3 doubled = -6, pred (>0) fails, dropped before unwrap.
    if (run_filter_pipeline(Maybe<int>{-3}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 0) {
        printf("[filter_false] expected counter=0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_filter_empty() {
    int counter = -1;
    // Empty Maybe → transform short-circuits to empty → filter sees empty →
    // monad-plus drops → unwrap_present sees empty → drops.
    if (run_filter_pipeline(Maybe<int>{}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 0) {
        printf("[filter_empty] expected counter=0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_bind_style_transform_present() {
    int counter = -1;
    // 5 → BindDoubleIfPositive returns Maybe<int>{10} → unwrap → counter += 10.
    if (run_bind_pipeline(Maybe<int>{5}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 10) {
        printf("[bind_present] expected counter=10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_bind_style_transform_drop() {
    int counter = -1;
    // -3 → BindDoubleIfPositive returns Maybe<int>{} → unwrap drops → counter=0.
    if (run_bind_pipeline(Maybe<int>{-3}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 0) {
        printf("[bind_drop] expected counter=0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Phase 3 functors and pipelines ────────────────────────────────────────

// for_each lambda used by the spawn test. Takes the unwrapped int and spawns
// `count` children. Each child task runs the trailing transform on `value`.
struct SpawnDoubleAsChildren {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int x) const {
        return DIMS<1>(x);  // spawn `x` children, one per index in 0..x
    }
};

// Child-side: each spawned task adds 1 to the counter. We use the parent
// task's value (forwarded via for_each's args) as a stand-in payload.
struct ChildCounterBump {
    int* counter;
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int /*ignored*/) const {
        #ifdef __CUDA_ARCH__
        atomicAdd(counter, 1);
        #endif
        return wrap(0);
    }
};

namespace {

int run_unwrap_or_pipeline(Maybe<int> input, int default_val, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .unwrap_or(default_val)
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

int run_wrap_in_pipeline(int input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    // int input → wrap_in<Maybe> → Flow<Maybe<int>>; DoubleIt is lifted;
    // unwrap_present extracts; CounterWrite records doubled value.
    auto test_flow = flow(executor)
        .wrap_in<Maybe>()
        .transform(DoubleIt{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

int run_for_each_pipeline(Maybe<int> input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    // Maybe<int> input → for_each (lifted; empty → spawn 0) → ChildCounterBump
    // per spawned child task. An empty Maybe spawns 0 children, so the
    // for_each must be marked .may_be_empty() (the ForEachEmpty case yields
    // DIMS 0, which otherwise trips the framework's empty-dims assertion).
    auto test_flow = flow(executor)
        .for_each(for_each_builder(SpawnDoubleAsChildren{}).may_be_empty())
        .transform(ChildCounterBump{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_unwrap_or_present() {
    int counter = -1;
    if (run_unwrap_or_pipeline(Maybe<int>{7}, 99, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 7) {
        printf("[unwrap_or_present] expected 7, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_unwrap_or_empty() {
    int counter = -1;
    if (run_unwrap_or_pipeline(Maybe<int>{}, 99, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 99) {
        printf("[unwrap_or_empty] expected 99, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_wrap_in_then_transform() {
    int counter = -1;
    if (run_wrap_in_pipeline(5, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // 5 → Maybe<int>{5} (wrap_in) → Maybe<int>{10} (lifted DoubleIt) → 10 → counter=10.
    if (counter != 10) {
        printf("[wrap_in] expected 10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_for_each_present() {
    int counter = -1;
    if (run_for_each_pipeline(Maybe<int>{3}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // Maybe<int>{3} → for_each spawns 3 children → counter += 1 thrice.
    if (counter != 3) {
        printf("[for_each_present] expected 3, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_for_each_empty() {
    int counter = -1;
    if (run_for_each_pipeline(Maybe<int>{}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // Empty input → for_each spawns 0 children → counter stays 0.
    if (counter != 0) {
        printf("[for_each_empty] expected 0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Phase 4: monadic reduce (skip-empty) ──────────────────────────────────

// Reducer that sums uint64_t values; same shape as SumReduceU64 in for_each
// tests. Lives here so the test is self-contained.
struct MaybeSumReducer {
    uint64_t state;
    uint32_t finalized_flag;

    __device__ MaybeSumReducer() : state(0), finalized_flag(0) {}

    __device__ static constexpr uint64_t default_value() { return 0; }

    template<typename Context>
    __device__ uint64_t operator()(Context& ctx, uint64_t value) {
        uint64_t old = atomicAdd((unsigned long long int*)&state,
                                 (unsigned long long int)value);
        __threadfence();
        return old;
    }

    __device__ bool try_finalize() {
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }

    __device__ uint64_t get_result() const { return state; }
};

// Each spawned task converts its tid into Maybe<uint64_t>: even → present,
// odd → empty. Drives the fanout test.
struct TidToMaybe {
    template<typename Context>
    __device__ Maybe<uint64_t> operator()(Context& ctx, uint64_t /*input*/) const {
        uint64_t tid = ctx.get_task_id();
        if ((tid % 2) == 0) return Maybe<uint64_t>{tid};
        return Maybe<uint64_t>{};
    }
};

struct SpawnNChildren {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, uint64_t n) const {
        return DIMS<1>(n);
    }
};

namespace {

// Single-input monadic reduce. Submits one Maybe<uint64_t>; the reduce
// accumulates if present, skips if empty. Returns both the resolved value
// and the was_skipped flag so the caller can assert against each.
int run_single_reduce_pipeline(Maybe<uint64_t> input,
                               uint64_t& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto test_flow = flow(executor).reduce(MaybeSumReducer{});

    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(input);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = handle.get();
    out_was_skipped = handle.was_skipped();
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Fan-out monadic reduce. For_each spawns N children; each child's tid
// drives TidToMaybe to produce mixed present/empty Maybes; reduce sums
// the present values.
int run_fanout_reduce_pipeline(uint64_t n, uint64_t& out_value) {
    ensure_allocator_monad_flow();

    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000;
    const uint64_t slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    // for_each spawns N children → each child turns its tid into
    // Maybe<uint64_t> (even=present, odd=empty) → reduce sums the present.
    auto test_flow = flow(executor)
        .for_each(SpawnNChildren{})
        .transform(TidToMaybe{})
        .reduce(MaybeSumReducer{});

    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(n);

    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = handle.get();
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_reduce_present() {
    uint64_t value = 0; bool was_skipped = true;
    if (run_single_reduce_pipeline(Maybe<uint64_t>{42}, value, was_skipped) != TEST_SUCCESS)
        return TEST_FAILURE;
    if (was_skipped || value != 42) {
        printf("[reduce_present] expected value=42 skipped=0, got value=%llu skipped=%d\n",
               (unsigned long long)value, (int)was_skipped);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_reduce_empty() {
    uint64_t value = 99; bool was_skipped = false;
    if (run_single_reduce_pipeline(Maybe<uint64_t>{}, value, was_skipped) != TEST_SUCCESS)
        return TEST_FAILURE;
    // Empty input → no accumulate, no EXTRACT → framework marks future skipped.
    if (!was_skipped) {
        printf("[reduce_empty] expected was_skipped=1, got 0 (value=%llu)\n",
               (unsigned long long)value);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_reduce_fanout_mixed() {
    uint64_t value = 0;
    // Spawn 10 children: tids 0..9. Even tids contribute (0+2+4+6+8 = 20).
    if (run_fanout_reduce_pipeline(10, value) != TEST_SUCCESS) return TEST_FAILURE;
    if (value != 20) {
        printf("[reduce_fanout_mixed] expected sum=20, got %llu\n",
               (unsigned long long)value);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Phase 5: edge cases ───────────────────────────────────────────────────

// User-defined monad: Expected<T, E>. Not MonadPlus (no canonical zero) —
// the trait registration below proves filter() would static_assert on
// Expected without breaking transform / reduce. The struct is intentionally
// minimal and matches the convention monad_traits expects: a `has_value()`
// method, `operator*()` for the inner value, and a default ctor that
// produces the error state.
template <typename T, typename E>
struct Expected {
    T    value{};
    E    error{};
    bool ok{false};

    constexpr Expected() = default;
    __host__ __device__ constexpr Expected(T v) : value(v), ok(true) {}

    static __host__ __device__ Expected with_error(E e) {
        Expected r;
        r.error = e;
        r.ok = false;
        return r;
    }

    __host__ __device__ bool     has_value() const { return ok; }
    __host__ __device__ T const& operator*()  const { return value; }
    __host__ __device__ T&       operator*()        { return value; }
};

// (Expected was defined at file scope above — no namespace to close here.)

// Traits specialization must live in `andes::`.
namespace andes {
template <typename T, typename E>
struct monad_traits<::Expected<T, E>> {
    using value_type = T;
    template <typename U> using rebind = ::Expected<U, E>;

    __host__ __device__ static ::Expected<T, E> pure(T v) {
        return ::Expected<T, E>{v};
    }

    template <typename F>
    __host__ __device__ static auto bind(::Expected<T, E> const& m, F&& f)
        -> decltype(f(std::declval<T const&>()))
    {
        using R = decltype(f(std::declval<T const&>()));
        if (m.has_value()) return f(*m);
        return R{};  // error / empty result of the same family
    }
};
// Deliberately NO monad_plus_traits specialization — Expected has no
// canonical zero element. Filter on Expected fires a clean static_assert.
}  // namespace andes

// ── Phase 5 functors ──────────────────────────────────────────────────────

struct ExpectedDoubler {
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

// Bind-style: user lambda returns Expected<int, char const*> directly.
struct ExpectedBindDoubler {
    template<typename Context>
    __host__ __device__ Expected<int, char const*> operator()(Context& ctx, int x) const {
        if (x < 0) return Expected<int, char const*>::with_error("negative");
        return Expected<int, char const*>{x * 2};
    }
};

// Reducer suitable for both Maybe<uint64_t> and Expected<uint64_t, ...>.
// (Same shape as MaybeSumReducer above.)

// Multi-element transform: returns CudaTuple<int, int>.
struct PairProducer {
    template<typename Context>
    __host__ __device__ CudaTuple<int, int> operator()(Context& ctx, int x) const {
        return wrap(x * 2, x * 3);
    }
};

// Downstream consumer for the multi-element fmap: receives the two
// Maybe<int> lanes that fall out of the lifted PairProducer and writes
// each present value into its own counter. Takes two args so the lift
// dispatch is bypassed (only single-arg dispatch fires).
struct TwoMaybeWrite {
    int* a; int* b;
    template<typename Context>
    __host__ __device__ CudaTuple<int> operator()(Context& ctx, Maybe<int> x, Maybe<int> y) const {
        #ifdef __CUDA_ARCH__
        if (x.has_value()) atomicAdd(a, *x);
        if (y.has_value()) atomicAdd(b, *y);
        #endif
        return wrap(0);
    }
};

// Long-chain step functors. ((((1 + 1) * 2) + 3) * 4) + 5 = 28 + 5 = 33.
struct AddOne   { template<typename C> __host__ __device__ CudaTuple<int> operator()(C&, int x) const { return wrap(x + 1); } };
struct MulTwo   { template<typename C> __host__ __device__ CudaTuple<int> operator()(C&, int x) const { return wrap(x * 2); } };
struct AddThree { template<typename C> __host__ __device__ CudaTuple<int> operator()(C&, int x) const { return wrap(x + 3); } };
struct MulFour  { template<typename C> __host__ __device__ CudaTuple<int> operator()(C&, int x) const { return wrap(x * 4); } };
struct AddFive  { template<typename C> __host__ __device__ CudaTuple<int> operator()(C&, int x) const { return wrap(x + 5); } };

namespace {

// Pipeline: Expected<int>{input} → transform → unwrap → counter write.
int run_expected_transform_pipeline(Expected<int, char const*> input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .transform(ExpectedDoubler{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Reduce pipeline for Expected.
int run_expected_reduce_pipeline(Expected<uint64_t, char const*> input,
                                  uint64_t& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto test_flow = flow(executor).reduce(MaybeSumReducer{});
    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_value = handle.get();
    out_was_skipped = handle.was_skipped();
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Bind-style Expected: user lambda returns Expected<int,...> directly. The
// trace's bind-vs-fmap detect should pass-through (not double-wrap into
// Expected<Expected<int,...>,...>). Verified by the chain being well-typed
// at unwrap_present (which expects Maybe-shape — here it's Expected-shape).
int run_expected_bind_pipeline(Expected<int, char const*> input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .transform(ExpectedBindDoubler{})  // returns Expected<int,...>; bind path
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Multi-element fmap: Maybe<int> → CudaTuple<Maybe<int>, Maybe<int>>.
// Downstream transform reads both lanes (each is Maybe<int>).
int run_multi_element_pipeline(Maybe<int> input, int& out_a, int& out_b) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int *d_a, *d_b;
    cudaMallocManaged(&d_a, sizeof(int));
    cudaMallocManaged(&d_b, sizeof(int));
    *d_a = 0; *d_b = 0;
    cudaDeviceSynchronize();

    // Lifted PairProducer maps Maybe<int> → CudaTuple<Maybe<int>, Maybe<int>>.
    // The two-arg downstream consumer takes raw Maybe<int>s directly (lift
    // dispatch is single-arg only), so each lane is checked independently.
    auto test_flow = flow(executor)
        .transform(PairProducer{})
        .transform(TwoMaybeWrite{d_a, d_b});

    auto finalized = test_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_a = *d_a;
    out_b = *d_b;
    cudaFree(d_a);
    cudaFree(d_b);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// Round-trip: int -> wrap_in<Maybe>() -> Maybe<int> -> unwrap_present -> int.
int run_roundtrip_pipeline(int input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .wrap_in<Maybe>()
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

// 5-deep monadic transform chain: ((((x+1)*2)+3)*4)+5.
int run_long_chain_pipeline(Maybe<int> input, int& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(int));
    *d_counter = 0;
    cudaDeviceSynchronize();

    auto test_flow = flow(executor)
        .transform(AddOne{})
        .transform(MulTwo{})
        .transform(AddThree{})
        .transform(MulFour{})
        .transform(AddFive{})
        .unwrap_present()
        .transform(CounterWrite{d_counter});

    auto finalized = test_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_expected_transform_ok() {
    int counter = -1;
    if (run_expected_transform_pipeline(Expected<int, char const*>{5}, counter) != TEST_SUCCESS)
        return TEST_FAILURE;
    if (counter != 10) {
        printf("[expected_transform_ok] expected 10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_expected_transform_error() {
    int counter = -1;
    if (run_expected_transform_pipeline(
            Expected<int, char const*>::with_error("err"), counter) != TEST_SUCCESS)
        return TEST_FAILURE;
    // Error → bind propagates empty → unwrap_present drops → counter stays 0.
    if (counter != 0) {
        printf("[expected_transform_error] expected 0, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_expected_reduce_ok() {
    uint64_t value = 0; bool was_skipped = true;
    if (run_expected_reduce_pipeline(
            Expected<uint64_t, char const*>{42}, value, was_skipped) != TEST_SUCCESS)
        return TEST_FAILURE;
    if (was_skipped || value != 42) {
        printf("[expected_reduce_ok] expected 42 not-skipped, got %llu skipped=%d\n",
               (unsigned long long)value, (int)was_skipped);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_expected_reduce_error() {
    uint64_t value = 99; bool was_skipped = false;
    if (run_expected_reduce_pipeline(
            Expected<uint64_t, char const*>::with_error("err"), value, was_skipped)
        != TEST_SUCCESS) return TEST_FAILURE;
    if (!was_skipped) {
        printf("[expected_reduce_error] expected was_skipped, got value=%llu\n",
               (unsigned long long)value);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_expected_bind_style() {
    int counter = -1;
    if (run_expected_bind_pipeline(Expected<int, char const*>{5}, counter) != TEST_SUCCESS)
        return TEST_FAILURE;
    // 5 → ExpectedBindDoubler returns Expected<int>{10} → unwrap → counter=10.
    // If dispatch wrongly used fmap, the type would be Expected<Expected<int>>
    // and the chain wouldn't compile — so green build alone proves bind-dispatch.
    if (counter != 10) {
        printf("[expected_bind_style] expected 10, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_multi_element_tuple_present() {
    int a = -1, b = -1;
    if (run_multi_element_pipeline(Maybe<int>{4}, a, b) != TEST_SUCCESS) return TEST_FAILURE;
    // PairProducer(4) returns (8, 12) — lifted to (Maybe<int>{8}, Maybe<int>{12}).
    // TwoMaybeWrite writes both lanes: a=8, b=12.
    if (a != 8 || b != 12) {
        printf("[multi_tuple_present] expected a=8 b=12, got a=%d b=%d\n", a, b);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_multi_element_tuple_empty() {
    int a = -1, b = -1;
    if (run_multi_element_pipeline(Maybe<int>{}, a, b) != TEST_SUCCESS) return TEST_FAILURE;
    // Empty input → fmap short-circuits → both lanes empty → both counters
    // stay 0.
    if (a != 0 || b != 0) {
        printf("[multi_tuple_empty] expected a=0 b=0, got a=%d b=%d\n", a, b);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_wrap_unwrap_roundtrip() {
    int counter = -1;
    if (run_roundtrip_pipeline(7, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 7) {
        printf("[roundtrip] expected 7, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_monad_long_chain() {
    int counter = -1;
    if (run_long_chain_pipeline(Maybe<int>{1}, counter) != TEST_SUCCESS) return TEST_FAILURE;
    // ((((1+1)*2)+3)*4)+5 = 33
    if (counter != 33) {
        printf("[long_chain] expected 33, got %d\n", counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Perf parity check ────────────────────────────────────────────────────

constexpr uint64_t kPerfN = 1'000'000;
// Expected sum for `((tid+1)*2)` over tid=0..N-1 is 2 * N * (N+1) / 2 = N*(N+1).
constexpr uint64_t kPerfExpected = kPerfN * (kPerfN + 1);

struct PerfSpawnN {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, uint64_t /*in*/) const {
        return DIMS<1>(kPerfN);
    }
};
struct PerfGetTidPlainU64 {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t /*in*/) const {
        return wrap(ctx.get_task_id());
    }
};
struct PerfGetTidMaybeU64 {
    template<typename Context>
    __device__ CudaTuple<Maybe<uint64_t>> operator()(Context& ctx, uint64_t /*in*/) const {
        return wrap(Maybe<uint64_t>{ctx.get_task_id()});
    }
};
struct PerfAddOneU64 {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        return wrap(x + 1);
    }
};
struct PerfMulTwoU64 {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        return wrap(x * 2);
    }
};

namespace {

int run_perf(bool monadic, uint64_t& out_value, double& out_ms) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 4096;
    const uint64_t blocks_in_pool = 4096, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    auto start = std::chrono::steady_clock::now();
    uint64_t value;
    if (monadic) {
        auto test_flow = flow(executor)
            .for_each(PerfSpawnN{})
            .transform(PerfGetTidMaybeU64{})     // → Maybe<uint64_t>
            .transform(PerfAddOneU64{})          // lifted (sees uint64_t)
            .transform(PerfMulTwoU64{})          // lifted
            .reduce(MaybeSumReducer{});          // monadic-skip reduce
        auto finalized = test_flow.finalize_with_result();
        auto handle = finalized.submit((uint64_t)0);
        executor->launch_tasks();
        cudaDeviceSynchronize();
        value = handle.get();
    } else {
        auto test_flow = flow(executor)
            .for_each(PerfSpawnN{})
            .transform(PerfGetTidPlainU64{})
            .transform(PerfAddOneU64{})
            .transform(PerfMulTwoU64{})
            .reduce(MaybeSumReducer{});
        auto finalized = test_flow.finalize_with_result();
        auto handle = finalized.submit((uint64_t)0);
        executor->launch_tasks();
        cudaDeviceSynchronize();
        value = handle.get();
    }
    auto end = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(end - start).count();
    out_value = value;

    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

// Under compute-sanitizer 1M concurrent task allocations push runtime
// gallatin contention past any practical SLURM budget. The perf parity
// tests prove "result is correct, wall-time is comparable to baseline"
// — neither is meaningful under sanitizer (every atomic op is
// instrumented). Skip both perf tests when ANDES_SANITIZER=1.
int test_perf_baseline_1M() {
    if (std::getenv("ANDES_SANITIZER") != nullptr) {
        printf("[perf_baseline_1M] skipped under sanitizer\n");
        return TEST_SUCCESS;
    }
    uint64_t value = 0; double ms = 0.0;
    if (run_perf(/*monadic=*/false, value, ms) != TEST_SUCCESS) return TEST_FAILURE;
    printf("[perf_baseline_1M] result=%llu (expected=%llu) time=%.2f ms\n",
           (unsigned long long)value, (unsigned long long)kPerfExpected, ms);
    if (value != kPerfExpected) {
        printf("  result mismatch!\n");
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_perf_monadic_1M() {
    if (std::getenv("ANDES_SANITIZER") != nullptr) {
        printf("[perf_monadic_1M] skipped under sanitizer\n");
        return TEST_SUCCESS;
    }
    uint64_t value = 0; double ms = 0.0;
    if (run_perf(/*monadic=*/true, value, ms) != TEST_SUCCESS) return TEST_FAILURE;
    printf("[perf_monadic_1M] result=%llu (expected=%llu) time=%.2f ms\n",
           (unsigned long long)value, (unsigned long long)kPerfExpected, ms);
    if (value != kPerfExpected) {
        printf("  result mismatch!\n");
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Monadic aggregate test ───────────────────────────────────────────────

// Aggregate passthrough — receives unwrapped uint64_t (after monad lift),
// returns it as the value to collect into the ConcurrentVector.
struct AggregatePassthroughU64 {
    template<typename Context>
    __host__ __device__ uint64_t operator()(Context& ctx, uint64_t x) const {
        return x;
    }
};

// Reads the final aggregate vector and writes its size into a counter.
struct WriteVectorSize {
    uint64_t* size_out;
    template<typename Context, typename Vec>
    __host__ __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vec* v) const {
        #ifdef __CUDA_ARCH__
        if (size_out && ctx.get_block_rank() == 0) {
            *size_out = v ? v->size() : 0;
        }
        #endif
        return wrap(v ? (uint64_t)v->size() : (uint64_t)0);
    }
};

namespace {

int run_monad_aggregate_pipeline(uint64_t n, uint64_t& out_size) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    uint64_t* d_size = nullptr;
    cudaMallocManaged(&d_size, sizeof(uint64_t));
    *d_size = 0;
    cudaDeviceSynchronize();

    // for_each spawns N → transform produces Maybe<uint64_t> (even tid =
    // present) → aggregate collects only present values → transform reads
    // vec size into the counter.
    auto test_flow = flow(executor)
        .for_each(SpawnNChildren{})
        .transform(TidToMaybe{})              // Maybe<uint64_t>
        .aggregate(AggregatePassthroughU64{}) // monadic skip-empty
        .transform(WriteVectorSize{d_size});

    auto finalized = test_flow.finalize();
    finalized.submit(n);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_size);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_size = *d_size;
    cudaFree(d_size);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_aggregate_fanout_mixed() {
    uint64_t vec_size = 0;
    // Spawn 10 children: tids 0..9. Even tids (5 of them) contribute.
    if (run_monad_aggregate_pipeline(10, vec_size) != TEST_SUCCESS) return TEST_FAILURE;
    if (vec_size != 5) {
        printf("[aggregate_fanout_mixed] expected size=5, got %llu\n",
               (unsigned long long)vec_size);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Monadic aggregate_by_key test ─────────────────────────────────────────

struct ABKTableCapacity {
    template<typename Ctx, typename... Args>
    __device__ DIMS<1> operator()(Ctx& ctx, Args... /*ignored*/) const { return DIMS<1>(8); }
};

// Maybe<uint64_t>-aware KV functor. The lambda body sees the unwrapped
// uint64_t after monadic lift. Keys cycle through 3 buckets.
struct MaybeKVFunctor {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx, uint64_t v) const {
        return make_tuple((int)(v % 3), 1);
    }
};

struct ABKSpawnTableCapacity {
    template<typename Ctx, typename Table>
    __device__ DIMS<1> operator()(Ctx& ctx, Table* table) const {
        return DIMS<1>(table->capacity);
    }
};

// for_each over a Table* spawns N children but the chain doesn't auto-add
// each child's tid to the args — this transform forwards (Table*, tid) so
// the downstream filter/count can read the slot index.
struct ABKPassTableAndTid {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<Table*, uint32_t> operator()(Ctx& ctx, Table* table) const {
        return wrap(table, (uint32_t)ctx.get_task_id());
    }
};

struct ABKFilterFilled {
    template<typename Ctx, typename Table>
    __device__ bool operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return table->is_index_filled(index);
    }
};

struct ABKCountSlotValues {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        auto kv = table->get_by_index(index);
        return wrap((uint64_t)kv.template get<1>()->size());
    }
};

namespace {

int run_monad_aggregate_by_key_pipeline(uint64_t n, uint64_t& out_total) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    // Pipeline: set capacity → spawn N → tid → Maybe (even=present) →
    // aggregate_by_key (skip-empty, lifted) → enumerate filled slots →
    // count per slot → sum.
    auto test_flow = flow(executor)
        .set_table_size(ABKTableCapacity{})
        .for_each(SpawnNChildren{})
        .transform(TidToMaybe{})
        .aggregate_by_key(MaybeKVFunctor{})
        .for_each(ABKSpawnTableCapacity{})
        .transform(ABKPassTableAndTid{})   // inject child tid into args
        .filter(ABKFilterFilled{})
        .transform(ABKCountSlotValues{})
        .reduce(MaybeSumReducer{});

    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(n);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_total = handle.get();
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_aggregate_by_key_fanout_mixed() {
    uint64_t total = 0;
    // Spawn 10 children: tids 0..9. Even tids (0,2,4,6,8) contribute to the
    // hash table; each contributes value=1; total values across all buckets
    // should be 5.
    if (run_monad_aggregate_by_key_pipeline(10, total) != TEST_SUCCESS)
        return TEST_FAILURE;
    if (total != 5) {
        printf("[aggregate_by_key_fanout_mixed] expected 5, got %llu\n",
               (unsigned long long)total);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Monadic subflow test ──────────────────────────────────────────────────

// Inner subflow lambdas — receive the unwrapped uint64_t (no Maybe), per
// the "fresh subflow" design decision.
struct InnerScaleByTen {
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        return wrap(x * 10);
    }
};

struct InnerAddToCounter {
    uint64_t* counter;
    template<typename Context>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, uint64_t x) const {
        #ifdef __CUDA_ARCH__
        atomicAdd((unsigned long long int*)counter, (unsigned long long int)x);
        #endif
        return wrap(x);
    }
};

namespace {

int run_monad_subflow_pipeline(uint64_t n, uint64_t& out_counter) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    uint64_t* d_counter = nullptr;
    cudaMallocManaged(&d_counter, sizeof(uint64_t));
    *d_counter = 0;
    cudaDeviceSynchronize();

    // Inner flow: takes uint64_t (NOT Maybe), scales by 10, accumulates
    // the result into d_counter. Inner is "fresh" — it sees the unwrapped
    // value via the subflow boundary's auto-unwrap.
    auto inner = flow(executor)
        .transform(InnerScaleByTen{})
        .transform(InnerAddToCounter{d_counter});

    // Outer flow: spawns N children, turns each tid into Maybe<uint64_t>
    // (even = present), then runs the inner subflow on each. Empty
    // Maybes skip the subflow entirely.
    auto outer = flow(executor)
        .for_each(SpawnNChildren{})
        .transform(TidToMaybe{})
        .subflow(inner);

    auto finalized = outer.finalize();
    finalized.submit(n);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_counter);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_counter = *d_counter;
    cudaFree(d_counter);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_subflow_fanout_mixed() {
    uint64_t counter = 0;
    // N=10: even tids 0,2,4,6,8 trigger subflow; inner computes tid*10 and
    // accumulates. Expected: 0+20+40+60+80 = 200.
    if (run_monad_subflow_pipeline(10, counter) != TEST_SUCCESS) return TEST_FAILURE;
    if (counter != 200) {
        printf("[subflow_fanout_mixed] expected 200, got %llu\n",
               (unsigned long long)counter);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Monadic recurse test ──────────────────────────────────────────────────

// Recurse lambda — spawns N children each with value 0. Each child task
// runs the same lambda; with value 0 it spawns nothing. Returns the value
// (which becomes the downstream args for the next chain step).
struct RecurseSpawnNChildren {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t n) const {
        for (uint64_t i = 0; i < n; i++) {
            ctx.subtask(RecurseSpawnNChildren{}, (uint64_t)0);
        }
        return wrap(n);
    }
};

struct ReturnOneU64Recurse {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t /*x*/) const {
        return wrap((uint64_t)1);
    }
};

namespace {

int run_monad_recurse_pipeline(Maybe<uint64_t> input,
                                uint64_t& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    // Outer pipeline: take Maybe<uint64_t> → recurse (monadic, unwraps) →
    // transform each task to 1 → reduce sum. Counts total tasks the recurse
    // spawned including the root.
    auto test_flow = flow(executor)
        .recurse(RecurseSpawnNChildren{})
        .transform(ReturnOneU64Recurse{})
        .reduce(MaybeSumReducer{});

    auto finalized = test_flow.finalize_with_result();
    auto handle = finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = handle.get();
    out_was_skipped = handle.was_skipped();
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

// ── Monadic while_loop test ───────────────────────────────────────────────

// Loop body decrements; condition continues while x > 0. User lambdas take
// the unwrapped uint64_t (no Maybe).
struct WhileDecrement {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t x) const {
        return wrap(x - 1);
    }
};
struct WhileGreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, uint64_t x) const {
        return x > 0;
    }
};
struct WhileStoreResult {
    uint64_t* result_ptr;
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx& ctx, uint64_t x) const {
        #ifdef __CUDA_ARCH__
        *result_ptr = x;
        #endif
        return wrap(x);
    }
};

namespace {

int run_monad_while_loop_pipeline(Maybe<uint64_t> input,
                                   uint64_t& out_result, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    const uint32_t n_queues = 32, tasks_per_queue = 1000;
    const uint64_t blocks_in_pool = 1000, slots_per_block = 1024;

    TestExecutor* executor = TestExecutor::generate_on_device(
        n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) return TEST_FAILURE;

    uint64_t* d_result = nullptr;
    cudaMallocManaged(&d_result, sizeof(uint64_t));
    *d_result = 9999;  // sentinel; rewritten by store-result only on present path
    cudaDeviceSynchronize();

    auto body = flow(executor).transform(WhileDecrement{});
    auto main_flow = flow(executor)
        .while_loop(WhileGreaterThanZero{}, body)
        .transform(WhileStoreResult{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        cudaFree(d_result);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_result = *d_result;
    out_was_skipped = (out_result == 9999);  // store-result didn't run → empty path
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_while_loop_present_and_empty() {
    // Present: Maybe<uint64_t>{5} → unwrap → loop runs (5→4→3→2→1→0) → final 0.
    {
        uint64_t value = 0; bool skipped = true;
        if (run_monad_while_loop_pipeline(Maybe<uint64_t>{5}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped || value != 0) {
            printf("[while_loop/present] expected value=0 not-skipped, got value=%llu skipped=%d\n",
                   (unsigned long long)value, (int)skipped);
            return TEST_FAILURE;
        }
    }
    // Empty: Maybe<uint64_t>{} → loop exits immediately → store-result runs
    // on default-init uint64_t (0). The skip-to-after-loop branch produces
    // value=0 then store-result writes 0.
    {
        uint64_t value = 99; bool skipped = false;
        if (run_monad_while_loop_pipeline(Maybe<uint64_t>{}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        // Empty path: loop never runs body; store-result writes whatever the
        // skip-task forwarded (default-init uint64_t = 0).
        if (value != 0) {
            printf("[while_loop/empty] expected value=0, got value=%llu\n",
                   (unsigned long long)value);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

int test_monad_recurse_fanout_mixed() {
    // Present case: Maybe<uint64_t>{5} → recurse unwraps → spawns 5 children
    // → 1 root + 5 children = 6 tasks contribute 1 each → sum = 6.
    {
        uint64_t value = 0; bool skipped = true;
        if (run_monad_recurse_pipeline(Maybe<uint64_t>{5}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped || value != 6) {
            printf("[recurse_fanout_mixed/present] expected 6 not-skipped, got %llu skipped=%d\n",
                   (unsigned long long)value, (int)skipped);
            return TEST_FAILURE;
        }
    }
    // Empty case: Maybe<uint64_t>{} → recurse short-circuits → no downstream
    // chain runs → future marked skipped.
    {
        uint64_t value = 99; bool skipped = false;
        if (run_monad_recurse_pipeline(Maybe<uint64_t>{}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (!skipped) {
            printf("[recurse_fanout_mixed/empty] expected was_skipped, got value=%llu\n",
                   (unsigned long long)value);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

// ── Monadic carry test ───────────────────────────────────────────────────
//
// Pipeline: input Maybe<int> → carry(x → carry x, passthrough x+1)
//   → transform that doubles → readd → transform that stores carried + doubled.
// Present: input 5 → carried=5, passthrough=6 → doubled=12 → readd→ (12, 5)
//                → final: 12 + 5 = 17.
// Empty: input {} → carry short-circuits → store-result never runs.

struct CarryStash {
    template<typename Ctx>
    __device__ CudaTuple<CudaTuple<int>, CudaTuple<int>> operator()(Ctx&, int x) const {
        return wrap(wrap(x), wrap(x + 1));
    }
};
struct DoublePassthrough {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const {
        return wrap(x * 2);
    }
};
struct StoreCarryPlusDouble {
    int* out;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int doubled, int carried) const {
        *out = doubled + carried;
        return wrap(doubled + carried);
    }
};

namespace {

int run_monad_carry_pipeline(Maybe<int> input, int& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_result = nullptr;
    cudaMallocManaged(&d_result, sizeof(int));
    *d_result = -1;
    cudaDeviceSynchronize();

    auto main_flow = flow(executor)
        .carry(CarryStash{})
        .transform(DoublePassthrough{})
        .readd()
        .transform(StoreCarryPlusDouble{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error (carry): %s\n", cudaGetErrorString(err));
        cudaFree(d_result);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = *d_result;
    out_was_skipped = (out_value == -1);
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_carry_present_and_empty() {
    {
        int value = 0; bool skipped = true;
        if (run_monad_carry_pipeline(Maybe<int>{5}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped || value != 17) {
            printf("[carry/present] expected value=17 not-skipped, got value=%d skipped=%d\n",
                   value, (int)skipped);
            return TEST_FAILURE;
        }
    }
    {
        int value = -1; bool skipped = false;
        if (run_monad_carry_pipeline(Maybe<int>{}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (!skipped) {
            printf("[carry/empty] expected was_skipped, got value=%d\n", value);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

// ── Monadic close test ───────────────────────────────────────────────────
//
// Pipeline: for_each(N) spawns N tasks, each transforms tid → Maybe<int>
// (even tid → present, odd → empty). All feed into close. Empty tasks
// skip try_finalize; only present tasks compete. The winner's stored
// Maybe<int> flows to the final transform that stores it. We don't
// assert *which* even tid wins (race), just that we get exactly one
// present value through.

struct CloseSpawnN {
    int n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int) const { return DIMS<1>(n); }
};
struct CloseMakeMaybe {
    template<typename Ctx>
    __device__ CudaTuple<Maybe<int>> operator()(Ctx& ctx, int) const {
        int tid = (int)ctx.get_task_id();
        if (tid % 2 == 0) return wrap(Maybe<int>{tid + 1});  // present, value = tid+1
        return wrap(Maybe<int>{});
    }
};
struct CloseStoreResult {
    int* out;
    template<typename Ctx>
    __device__ CudaTuple<Maybe<int>> operator()(Ctx&, Maybe<int> m) const {
        if (m.has_value()) *out = *m;
        else *out = -2;  // shouldn't happen — only present winner reaches here
        return wrap(m);
    }
};

namespace {

int run_monad_close_pipeline(int n, int& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_result = nullptr;
    cudaMallocManaged(&d_result, sizeof(int));
    *d_result = -1;
    cudaDeviceSynchronize();

    auto main_flow = flow(executor)
        .for_each(CloseSpawnN{n})
        .transform(CloseMakeMaybe{})
        .close()
        .transform(CloseStoreResult{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error (close): %s\n", cudaGetErrorString(err));
        cudaFree(d_result);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = *d_result;
    out_was_skipped = (out_value == -1);
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_close_fanout_mixed() {
    // Mixed present/empty fan-in of 8 tasks (4 present, 4 empty).
    // Winner is some even tid → result is (even_tid + 1) → odd value in [1, 7].
    {
        int value = 0; bool skipped = true;
        if (run_monad_close_pipeline(8, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped) {
            printf("[close/mixed] unexpected skip\n");
            return TEST_FAILURE;
        }
        if (value < 1 || value > 7 || (value % 2) == 0) {
            printf("[close/mixed] expected odd in [1,7], got %d\n", value);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}

// ── Monadic device_subflow test ──────────────────────────────────────────
//
// Pipeline: input Maybe<int> → device_subflow(functor) → transform(store).
// The user functor takes raw int (unwrapped from Maybe), constructs an
// inner device-finalized flow that doubles the value, returns its
// DeviceFuture<int>*. The host chain's downstream transform receives
// the auto-unwrapped int.
//
// Present: Maybe<int>{5} → inner flow runs (5*2=10) → store 10.
// Empty:   Maybe<int>{} → device_subflow short-circuits — no inner flow
//          allocated, no future, no continuation. store-result never runs.

struct MonadDevSubDouble {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const {
        return wrap(x * 2);
    }
};

struct MonadDevSubFunctor {
    TestExecutor* exec;
    template<typename Ctx>
    __device__ DeviceFuture<int>* operator()(Ctx& ctx, int x) const {
        auto f = flow(exec).transform(MonadDevSubDouble{});
        auto finalized = f.device_finalize();
        using FlowType = decltype(f);
        auto* future = DeviceFinalizedFlow<FlowType, TestExecutor>::template make_future<int>();
        finalized.submit_with_future(ctx.round, future, x);
        return future;
    }
};

struct MonadDevSubStore {
    int* out;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const {
        *out = x;
        return wrap(x);
    }
};

namespace {

int run_monad_devsub_pipeline(Maybe<int> input, int& out_value, bool& out_was_skipped) {
    ensure_allocator_monad_flow();
    TestExecutor* executor = TestExecutor::generate_on_device(32, 1000, 1000, 1024);
    if (executor == nullptr) return TEST_FAILURE;

    int* d_result = nullptr;
    cudaMallocManaged(&d_result, sizeof(int));
    *d_result = -1;
    cudaDeviceSynchronize();

    auto main_flow = flow(executor)
        .device_subflow(MonadDevSubFunctor{executor})
        .transform(MonadDevSubStore{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(input);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error (devsub): %s\n", cudaGetErrorString(err));
        cudaFree(d_result);
        TestExecutor::free_on_device(executor);
        return TEST_FAILURE;
    }

    out_value = *d_result;
    out_was_skipped = (out_value == -1);
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);
    return TEST_SUCCESS;
}

}  // namespace

int test_monad_device_subflow_present_and_empty() {
    {
        int value = 0; bool skipped = true;
        if (run_monad_devsub_pipeline(Maybe<int>{5}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (skipped || value != 10) {
            printf("[devsub/present] expected value=10 not-skipped, got value=%d skipped=%d\n",
                   value, (int)skipped);
            return TEST_FAILURE;
        }
    }
    {
        int value = -1; bool skipped = false;
        if (run_monad_devsub_pipeline(Maybe<int>{}, value, skipped) != TEST_SUCCESS)
            return TEST_FAILURE;
        if (!skipped) {
            printf("[devsub/empty] expected was_skipped, got value=%d\n", value);
            return TEST_FAILURE;
        }
    }
    return TEST_SUCCESS;
}
