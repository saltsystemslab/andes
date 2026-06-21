// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "inline_optimization_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>

using namespace andes;
// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

static void ensure_inline_optimization_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        initialized = true;
    }
}

// ============================================================================
// Functors shared across the inline-path tests.
//
// NB: `GenerateNU64` is named to distinguish it from `GenerateN` in
// device_flow_wrapper.cu — both would be at file scope so a clash would
// trip ODR when the monolithic allTests target links all wrappers
// together.
// ============================================================================

struct GenerateNU64 {
    uint64_t n;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>(n);
    }
};

struct TidPlusOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        return wrap(static_cast<int>(ctx.get_task_id()) + 1);
    }
};

struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct CaptureInt {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        *dest = x;
        return wrap(x);
    }
};

struct DecrementInt {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int x) const {
        return wrap(x - 1);
    }
};

struct GreaterThanZero {
    template<typename Ctx>
    __device__ bool operator()(Ctx& ctx, int x) const {
        return x > 0;
    }
};

struct SumReducer {
    int sum = 0;
    bool finalized = false;
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    __device__ int get_result() const { return sum; }
    __device__ static int default_value() { return 0; }
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

struct WriteIntPtr {
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int x) const {
        *dest = x;
        return wrap();
    }
};

// ============================================================================
// Trait sanity checks
//
// These are pure compile-time tests that verify TaskPath::first_group_inline_safe
// is computed correctly across the three relevant flow shapes.  They do not
// touch the device.
// ============================================================================

int test_inline_trait_for_each_first() {
    // Flow: for_each(N) -> transform -> reduce.
    // Group 0 is [BUILD_METADATA, FOR_EACH], block_size==1, inline-safe.
    TestExecutor* dummy = nullptr;
    auto f = flow(dummy)
        .for_each(GenerateNU64{4})
        .transform(TidPlusOne{})
        .reduce(SumReducer{});
    using FT = decltype(f);
    using TP = TaskPath<FT, TestExecutor>;
    static_assert(TP::first_group_ends_with_for_each,
                  "for_each-first flow must end Group 0 with FOR_EACH");
    static_assert(TP::first_group_inline_safe,
                  "for_each-first flow with default block_size must be inline-safe");
    return TEST_SUCCESS;
}

int test_inline_trait_transform_first() {
    // Flow: transform -> for_each -> reduce.
    // FOR_EACH terminates the group it sits in, so Group 0 = [transform,
    // for_each] — its last holder IS the FOR_EACH. A leading transform with
    // default block_size==1 is now part of the single-threaded setup prefix
    // that runs inline at submit (setup transforms + the for_each spawn happen
    // before any executor round), so this flow IS inline-safe.
    TestExecutor* dummy = nullptr;
    auto f = flow(dummy)
        .transform(AddOne{})
        .for_each(GenerateNU64{4})
        .reduce(SumReducer{});
    using FT = decltype(f);
    using TP = TaskPath<FT, TestExecutor>;
    static_assert(TP::first_group_ends_with_for_each,
                  "transform->for_each flow must end Group 0 with FOR_EACH");
    static_assert(TP::first_group_inline_safe,
                  "transform-first flow ending Group 0 with FOR_EACH is inline-safe "
                  "(leading transforms run in the setup phase)");
    return TEST_SUCCESS;
}

int test_inline_trait_block_size_gt_one() {
    // Flow: transform.block<4>() -> for_each -> reduce.  The first holder of
    // Group 0 is the transform with block_size==4, so first_group_ends_with_for_each
    // bails on the FirstHolder::block_size != 1 gate and inline_safe is false.
    // (We avoid putting .block<N>() on the for_each holder itself because doing
    // so converts it from for_each_holder to lambda_holder in the chain — a
    // separate latent issue unrelated to the inline optimization.)
    TestExecutor* dummy = nullptr;
    auto f = flow(dummy)
        .transform(AddOne{}).block<4>()
        .for_each(GenerateNU64{4})
        .reduce(SumReducer{});
    using FT = decltype(f);
    using TP = TaskPath<FT, TestExecutor>;
    static_assert(!TP::first_group_inline_safe,
                  "Group 0 first-holder block_size>1 must NOT be inline-safe");
    return TEST_SUCCESS;
}

int test_inline_trait_may_smem_alloc_opt_out() {
    // Flow: for_each(builder.may_smem_alloc()) -> tid+1 -> reduce.  The user
    // has flagged the for_each lambda as potentially calling ctx.allocate(),
    // so the inline path must NOT be selected even though everything else
    // looks inline-safe.  Compile-time trait check only — no kernel launch.
    TestExecutor* dummy = nullptr;
    auto f = flow(dummy)
        .for_each(for_each_builder(GenerateNU64{4}).may_smem_alloc())
        .transform(TidPlusOne{})
        .reduce(SumReducer{});
    using FT = decltype(f);
    using TP = TaskPath<FT, TestExecutor>;
    static_assert(TP::first_group_ends_with_for_each,
                  "Group 0 still ends with FOR_EACH regardless of may_smem_alloc");
    static_assert(!TP::first_group_inline_safe,
                  ".may_smem_alloc() must disable first_group_inline_safe");
    return TEST_SUCCESS;
}

int test_inline_trait_may_smem_alloc_fallback_runs() {
    // Same flow as above (for_each marked may_smem_alloc) — confirm the
    // executor fallback still produces the correct numeric result, i.e. the
    // opt-out doesn't break the non-inline path.
    ensure_inline_optimization_allocator();

    constexpr int N = 5;
    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    auto main_flow = flow(executor)
        .for_each(for_each_builder(GenerateNU64{N}).may_smem_alloc())
        .transform(TidPlusOne{})
        .reduce(SumReducer{});

    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);

    int expected = N * (N + 1) / 2;
    printf("may_smem_alloc fallback: expected %d, got %d\n", expected, value);
    return (value == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Main-flow inline path
//
// Flow: for_each(N) -> tid+1 -> reduce(sum).
// Group 0 is inline-safe — submit_with_future_kernel runs Group 0 inline and
// the for_each handler enqueues Group 1 (tid+1) directly.  Result must equal
// 1+2+...+N.
// ============================================================================

int test_main_flow_inline_for_each_reduce() {
    ensure_inline_optimization_allocator();

    constexpr int N = 8;
    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    auto main_flow = flow(executor)
        .for_each(GenerateNU64{N})
        .transform(TidPlusOne{})
        .reduce(SumReducer{});

    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;

    TestExecutor::free_on_device(executor);

    int expected = N * (N + 1) / 2;
    printf("main-flow inline: expected %d, got %d\n", expected, value);
    return (value == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Subflow inline path
//
// Outer flow: subflow(inner) -> capture, where inner = for_each(N) -> tid+1
// -> reduce(sum).  The SUBFLOW handler in task.cuh sees first_group_inline_safe
// is true on the inner TaskPath and runs Group 0 inline.
// ============================================================================

int test_subflow_inline_for_each_reduce() {
    ensure_inline_optimization_allocator();

    constexpr int N = 6;
    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    auto inner = flow(executor)
        .for_each(GenerateNU64{N})
        .transform(TidPlusOne{})
        .reduce(SumReducer{});

    auto outer = flow(executor)
        .subflow(inner)
        .transform(CaptureInt{d_result});

    auto finalized = outer.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    int expected = N * (N + 1) / 2;
    printf("subflow inline: expected %d, got %d\n", expected, h_result);
    return (h_result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// While-body inline path
//
// Outer flow: while_loop(x>0, body) -> capture, where body's Group 0 is a
// 1-thread for_each.  The body decrements via reduce; after K iterations the
// captured value must be 0.
//
// The body is: for_each(1) -> tid+0 -> reduce(sum-of-decrement).  We use a
// minimal body that produces (x-1) each iteration so the loop terminates.
// ============================================================================

struct DecrementByForEach {
    // Returns DIMS<1>(1) so body's Group 0 has a 1-thread for_each.
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>(1);
    }
};

struct PassDecrement {
    int* prev_x;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, int) const {
        return wrap(*prev_x - 1);
    }
};

int test_while_body_inline_for_each() {
    ensure_inline_optimization_allocator();

    TestExecutor* executor = TestExecutor::generate_on_device(8, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));

    // Body Group 0 = for_each(1) — inline-safe.  Body produces (x-1) by
    // running a 1-thread for_each then a reduce that returns the decremented
    // value via tid+1 then a transform that subtracts 2.
    //
    // Simpler: use a body that's just `for_each(1) -> transform(x-1)` — but
    // the body's Group 0 ends with FOR_EACH so it is itself a flow whose
    // Group 0 is inline-safe.  Each loop iteration's body runs Group 0 inline.
    auto body = flow(executor)
        .for_each(DecrementByForEach{})
        .transform(DecrementInt{});

    auto main_flow = flow(executor)
        .while_loop(GreaterThanZero{}, body)
        .transform(CaptureInt{d_result});

    auto finalized = main_flow.finalize();
    finalized.submit(3);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    printf("while-body inline: expected 0, got %d\n", h_result);
    return (h_result == 0) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Fallback path: Group 0 starts with TRANSFORM (no inline)
// ============================================================================

int test_fallback_transform_first() {
    ensure_inline_optimization_allocator();

    constexpr int N = 4;
    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    auto main_flow = flow(executor)
        .transform(AddOne{})
        .for_each(GenerateNU64{N})
        .transform(TidPlusOne{})
        .reduce(SumReducer{});

    auto finalized = main_flow.finalize_with_result();
    auto handle = finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    auto result = handle.get();
    int value = result;
    TestExecutor::free_on_device(executor);

    int expected = N * (N + 1) / 2;
    printf("fallback (transform-first): expected %d, got %d\n", expected, value);
    return (value == expected) ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// Device-side flow::submit() inline path (T2)
//
// A host-finalized flow spawns a transform whose body constructs a NEW flow on
// device with for_each as Group 0 and submits it via flow::submit().  The new
// flow writes the per-tid value to a device array; the host reads it back.
// ============================================================================

struct WriteAtIndex {
    int* arr;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int) const {
        int tid = static_cast<int>(ctx.get_task_id());
        arr[tid] = tid + 1;
        return wrap();
    }
};

struct SpawnInlineForEach {
    TestExecutor* exec;
    int* arr;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int) const {
        auto f = flow(exec)
            .for_each(GenerateNU64{4})
            .transform(WriteAtIndex{arr});
        f.submit(ctx.round, 0);
        return wrap();
    }
};

int test_device_flow_submit_inline_for_each() {
    ensure_inline_optimization_allocator();

    constexpr int N = 4;
    TestExecutor* executor = TestExecutor::generate_on_device(5, 1000, 50, 64);
    if (!executor) return TEST_FAILURE;

    int* d_arr;
    cudaMalloc(&d_arr, N * sizeof(int));
    cudaMemset(d_arr, 0, N * sizeof(int));

    auto host_flow = flow(executor)
        .transform(SpawnInlineForEach{executor, d_arr});
    auto finalized = host_flow.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_arr[N];
    cudaMemcpy(h_arr, d_arr, N * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_arr);
    TestExecutor::free_on_device(executor);

    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (h_arr[i] != i + 1) ok = false;
    }
    printf("device flow::submit inline: arr=[%d,%d,%d,%d] (expect 1,2,3,4)\n",
           h_arr[0], h_arr[1], h_arr[2], h_arr[3]);
    return ok ? TEST_SUCCESS : TEST_FAILURE;
}

// ============================================================================
// DeviceFinalizedFlow::submit_with_future inline path (T3)
//
// A host-finalized flow spawns a transform whose body constructs a new flow,
// device-finalizes it, and submits it with a future.  A reader continuation
// pulls the future's value back to a device pointer.
// ============================================================================

struct SpawnDeviceFinalizeInline {
    TestExecutor* exec;
    int* dest;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int input) const {
        auto inner = flow(exec)
            .for_each(GenerateNU64{4})
            .transform(TidPlusOne{})
            .reduce(SumReducer{});
        auto fin = inner.device_finalize();
        using FlowType = decltype(inner);
        auto* future = DeviceFinalizedFlow<FlowType, TestExecutor>::template make_future<int>();
        fin.submit_with_future(ctx.round, future, input);

        auto reader = flow(exec).transform(WriteIntPtr{dest});
        reader.submit(ctx.round, future);
        return wrap();
    }
};

int test_device_finalize_inline_for_each() {
    ensure_inline_optimization_allocator();

    TestExecutor* executor = TestExecutor::generate_on_device(8, 2000, 100, 64);
    if (!executor) return TEST_FAILURE;

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    auto host_flow = flow(executor)
        .transform(SpawnDeviceFinalizeInline{executor, d_result});
    auto finalized = host_flow.finalize();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    TestExecutor::free_on_device(executor);

    int expected = 4 * 5 / 2;  // sum 1..4 = 10
    printf("device_finalize inline: expected %d, got %d\n", expected, h_result);
    return (h_result == expected) ? TEST_SUCCESS : TEST_FAILURE;
}
